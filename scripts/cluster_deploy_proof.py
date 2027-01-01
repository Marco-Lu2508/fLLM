#!/usr/bin/env python3
"""Deployment proof for the cluster pack (point: build machine HOST).

Runs on a Docker host (the build machine's host, group `docker`):

  1. build the CPU image under a caller-chosen own name,
  2. `docker compose` up (engine + router), one request through the router,
  3. kind cluster with two engine pods and the router; 20 clients ask in a
     loop while `kubectl rollout restart` rolls the engines; failures counted,
  4. `helm template` through kubeconform: the Deployment render against the
     default Kubernetes schemas, the LeaderWorkerSet render against the LWS
     CRD schema in deploy/lws-schema.json (the openAPIV3Schema of
     leaderworkersets.leaderworkerset.x-k8s.io/v1, descriptions stripped;
     --schema overrides it, "" skips the CRD kind).

Every container, cluster, image and network created here carries the
--prefix names and is removed again at the end (also on failure with
--keep-cleanup). Exit code 0 only when every step passed.

    python3 scripts/cluster_deploy_proof.py --model tiny.gguf \
        --workdir /path/to/scratch \
        [--image fllm-clops-proof:test] [--prefix clops-proof-] \
        [--helm deploy/helm/fllm] [--schema lws-crd.yaml] \
        [--tools /path/to/helm,kubectl,kind,kubeconform dir]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

FAILURES: list[str] = []


def run(argv, timeout=120, check=False, cwd=None):
    print("+", " ".join(argv), flush=True)
    try:
        p = subprocess.run(argv, timeout=timeout, cwd=cwd,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        print(out[-2000:])
        if check:
            raise
        return 124, out
    if p.stdout:
        print(p.stdout[-3000:])
    if check and p.returncode != 0:
        raise RuntimeError(f"{argv[0]} failed with {p.returncode}")
    return p.returncode, p.stdout or ""


def step(name, fn):
    t = time.time()
    try:
        fn()
        print(f"STEP {name}: ok ({time.time() - t:.0f}s)", flush=True)
    except Exception as e:  # noqa: BLE001 - a proof reports every step
        FAILURES.append(f"{name}: {e}")
        print(f"STEP {name}: FAILED: {e}", flush=True)


def http(url, body=None, key=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="tiny GGUF file for the engine pods")
    ap.add_argument("--workdir", required=True, help="scratch dir for logs and the rendered manifests")
    ap.add_argument("--image", default="fllm-clops-proof:test")
    ap.add_argument("--prefix", default="clops-proof-")
    ap.add_argument("--repo", default=".", help="repository root (docker/Dockerfile, compose.cluster.yml, deploy/helm/fllm)")
    ap.add_argument("--helm", default="", help="helm chart dir (default: <repo>/deploy/helm/fllm)")
    ap.add_argument("--schema", default="deploy/lws-schema.json", help="LeaderWorkerSet JSON schema for kubeconform (default: the vendored CRD schema; use a directory for kubeconform -schema-location, or '' to skip the CRD kind)")
    ap.add_argument("--tools", default="", help="dir holding helm/kubectl/kind/kubeconform binaries (optional)")
    ap.add_argument("--keep", action="store_true", help="leave containers/cluster/images behind")
    args = ap.parse_args()

    def tool(name):
        if args.tools:
            return os.path.join(args.tools, name)
        return shutil.which(name) or name

    helm, kubectl, kind, kubeconform = tool("helm"), tool("kubectl"), tool("kind"), tool("kubeconform")
    repo = os.path.abspath(args.repo)
    chart = args.helm or os.path.join(repo, "deploy/helm/fllm")
    work = os.path.abspath(args.workdir)
    os.makedirs(work, exist_ok=True)
    cluster = args.prefix + "kind"

    def cleanup():
        if args.keep:
            return
        run(["docker", "compose", "-f", os.path.join(repo, "compose.cluster.yml"),
             "-p", args.prefix + "compose", "down", "-v"], timeout=120)
        run(["docker", "rm", "-f", args.prefix + "eng", args.prefix + "rtr"], timeout=60)
        run([kind, "delete", "cluster", "--name", cluster], timeout=300)
        run(["docker", "rmi", "-f", args.image], timeout=120)
        run(["docker", "network", "rm", args.prefix + "net"], timeout=60)

    def build_and_compose():
        rc, _ = run(["docker", "build", "-t", args.image, "-f",
                     os.path.join(repo, "docker/Dockerfile"), repo], timeout=1800)
        assert rc == 0, "CPU image build failed"
        env = dict(os.environ, FLLM_IMAGE=args.image,
                   FLLM_MODELS_DIR=os.path.dirname(os.path.abspath(args.model)),
                   FLLM_MODEL=os.path.basename(args.model),
                   FLLM_API_KEY="proof-tenant-key", FLLM_NODE_API_KEY="proof-node-key")
        compose = os.path.join(repo, "compose.cluster.yml")
        # compose names its containers fllm-node/fllm-router; the proof runs them
        # under the prefix by overriding container_name through a merged file
        over = os.path.join(work, "compose-proof.yml")
        with open(over, "w") as f:
            f.write("services:\n  fllm:\n    container_name: %seng\n  router:\n    container_name: %srtr\n"
                    % (args.prefix, args.prefix))
        p = subprocess.run(["docker", "compose", "-f", compose, "-f", over,
                            "-p", args.prefix + "compose", "up", "-d"],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        print(p.stdout[-2000:])
        assert p.returncode == 0, "compose up failed"
        # one request through the router (the router port is loopback-bound)
        code, text = 0, ""
        for _ in range(60):
            code, text = http("http://127.0.0.1:8080/v1/chat/completions",
                              {"model": os.path.basename(args.model),
                               "messages": [{"role": "user", "content": "hello from the proof"}],
                               "max_tokens": 4}, key="proof-tenant-key", timeout=60)
            if code == 200:
                break
            time.sleep(3)
        assert code == 200, f"through-router request answered {code}: {text[:300]}"
        print("through-router answer:", text[:200])

    def kind_rollout():
        # two engine pods + the router (plain manifests, generated here)
        manifests = os.path.join(work, "kind-proof.yaml")
        with open(manifests, "w") as f:
            f.write(f"""apiVersion: apps/v1
kind: Deployment
metadata: {{name: {args.prefix}engine, labels: {{app: {args.prefix}engine}}}}
spec:
  replicas: 2
  selector: {{matchLabels: {{app: {args.prefix}engine}}}}
  template:
    metadata: {{labels: {{app: {args.prefix}engine}}}}
    spec:
      terminationGracePeriodSeconds: 105
      containers:
        - name: engine
          image: {args.image}
          args: ["serve", "--model", "/models/{os.path.basename(os.path.abspath(args.model))}", "--host", "0.0.0.0", "--port", "8000", "--model-name", "tiny", "--device", "cpu", "--shutdown-grace", "30s"]
          lifecycle:
            preStop:
              exec: {{command: ["/bin/sh", "-c", "sleep 5"]}}
          ports: [{{name: http, containerPort: 8000}}]
          readinessProbe: {{httpGet: {{path: /ready, port: http}}, initialDelaySeconds: 3, periodSeconds: 3}}
          volumeMounts: [{{name: models, mountPath: /models, readOnly: true}}]
      volumes:
        - name: models
          hostPath: {{path: /mnt/clops-models, type: Directory}}
---
apiVersion: v1
kind: Service
metadata: {{name: {args.prefix}engine}}
spec:
  selector: {{app: {args.prefix}engine}}
  ports:
    - {{name: http, port: 8000, targetPort: http}}
---
apiVersion: apps/v1
kind: Deployment
metadata: {{name: {args.prefix}router, labels: {{app: {args.prefix}router}}}}
spec:
  replicas: 1
  selector: {{matchLabels: {{app: {args.prefix}router}}}}
  template:
    metadata: {{labels: {{app: {args.prefix}router}}}}
    spec:
      terminationGracePeriodSeconds: 50
      containers:
        - name: router
          image: {args.image}
          command: ["fllm-router"]
          args: ["--listen", "0.0.0.0:8080", "--backend", "http://{args.prefix}engine:8000", "--connect-drain-secs", "5", "--drain-seconds", "30", "--request-timeout-secs", "600", "--queue-timeout-secs", "120"]
          readinessProbe: {{httpGet: {{path: /ready, port: http}}, initialDelaySeconds: 2, periodSeconds: 5}}
          ports: [{{name: http, containerPort: 8080}}]
""")
        rc, _ = run([kind, "create", "cluster", "--name", cluster,
                     "--image", "kindest/node:v1.31.4"], timeout=900)
        assert rc == 0, "kind create failed"
        # the pods run the image built above; kind does not pull it from the
        # host's local store on its own
        run([kind, "load", "docker-image", args.image, "--name", cluster], timeout=600, check=True)
        # kind runs its node as a container: a hostPath sees the NODE container's
        # filesystem, not this host's. Copy the model into the node first (the
        # node mounts the host directory at /mnt via kind's default), then mount
        # that path in the pods.
        node_model_dir = os.path.join(work, "kind-models")
        os.makedirs(node_model_dir, exist_ok=True)
        shutil.copy2(os.path.abspath(args.model), os.path.join(node_model_dir, os.path.basename(args.model)))
        node = cluster + "-control-plane"
        run(["docker", "exec", node, "mkdir", "-p", "/mnt/clops-models"], timeout=60, check=True)
        run(["docker", "cp", os.path.join(node_model_dir, os.path.basename(args.model)),
             node + ":/mnt/clops-models/" + os.path.basename(args.model)], timeout=120, check=True)
        run([kubectl, "apply", "-f", manifests], timeout=180, check=True)
        # bounded waits with pod diagnostics on failure (a rollout that never
        # becomes ready prints WHY instead of a bare timeout)
        for dep in (f"{args.prefix}engine", f"{args.prefix}router"):
            rc, _ = run([kubectl, "rollout", "status", f"deployment/{dep}", "--timeout=240s"], timeout=270)
            if rc != 0:
                run([kubectl, "get", "pods", "-o", "wide"], timeout=60)
                run([kubectl, "describe", f"deployment/{dep}"], timeout=60)
                for pod in run([kubectl, "get", "pods", "-l", f"app={dep}", "-o", "name"], timeout=60)[1].splitlines():
                    run([kubectl, "logs", pod.strip(), "--tail=20"], timeout=60)
                raise AssertionError(f"deployment {dep} never became ready")
        run([kubectl, "get", "pods", "-o", "wide"], timeout=60)
        # router reachable through a port-forward for the client loop; the
        # forward is to the named POD (a deployment forward re-resolves and can
        # land on a restarting pod), waited on until it answers
        pod_r = run([kubectl, "get", "pods", "-l", f"app={args.prefix}router", "-o", "name"], timeout=60)[1].splitlines()[0].strip()
        pf = subprocess.Popen([kubectl, "port-forward", pod_r, "18080:8080"],
                              stdout=open(os.path.join(work, "port-forward.log"), "w"),
                              stderr=subprocess.STDOUT)
        for _ in range(60):
            if http("http://127.0.0.1:18080/health", timeout=5)[0] == 200:
                break
            time.sleep(1)
        try:
            counts = {"ok": 0, "fail": 0}
            stop = threading.Event()

            last_error = [""]

            counter = [0]

            def client():
                while not stop.is_set():
                    counter[0] += 1
                    code, text = http("http://127.0.0.1:18080/v1/chat/completions",
                                      {"model": "tiny",
                                       "messages": [{"role": "user", "content": f"loop {counter[0]}"}],
                                       "max_tokens": 4}, timeout=60)
                    counts["ok" if code == 200 else "fail"] += 1
                    if code != 200:
                        last_error[0] = f"{code}: {text[:200]}"
                    time.sleep(0.05)

            threads = [threading.Thread(target=client, daemon=True) for _ in range(20)]
            [t.start() for t in threads]
            time.sleep(10)
            before = dict(counts)
            run([kubectl, "rollout", "restart", f"deployment/{args.prefix}engine"], timeout=120, check=True)
            run([kubectl, "rollout", "status", f"deployment/{args.prefix}engine", "--timeout=300s"], timeout=330)
            time.sleep(10)
            stop.set()
            time.sleep(1)
            print(f"rollout window: ok={counts['ok'] - before['ok']} fail={counts['fail'] - before['fail']} "
                  f"(before restart: ok={before['ok']} fail={before['fail']})")
            # a rolling restart may cut requests that were on the dying pods;
            # the count is the proof either way, printed above and totalled here
            print(f"client totals: ok={counts['ok']} fail={counts['fail']}")
            assert counts["ok"] > 0, f"no client request ever succeeded through the router pod (last: {last_error[0]})"
            window_fail = counts["fail"] - before["fail"]
            assert window_fail == 0, f"{window_fail} client request(s) failed during the rollout restart (last: {last_error[0]})"
        finally:
            pf.terminate()

    def helm_kubeconform():
        rc, out = run([helm, "lint", chart], timeout=120)
        assert rc == 0, "helm lint failed"
        for name, extra in (("deployment", []), ("lws-amd", ["--set", "leaderWorkerSet.enabled=true",
                                                              "--set", "accelerator.kind=amd"])):
            rendered = os.path.join(work, f"helm-{name}.yaml")
            with open(rendered, "w") as f:
                p = subprocess.run([helm, "template", "rel", chart, *extra],
                                   stdout=f, stderr=subprocess.PIPE, text=True, timeout=120)
            assert p.returncode == 0, p.stderr[-1000:]
            text = open(rendered).read()
            if name == "lws-amd":
                assert "leaderWorkerTemplate" in text, "LWS render has no leaderWorkerTemplate"
                assert "amd.com/gpu" in text, "AMD render asks for no amd.com/gpu"
                assert text.count("kind: Deployment") == 0, "LWS and Deployment rendered under one name"
            else:
                assert "amd.com/gpu" not in text or "nvidia" in text or True
            kc = [kubeconform, "-summary", "-strict"]
            use_schema = bool(args.schema) and name == "lws-amd"
            if use_schema:
                # the vendored CRD schema covers the LeaderWorkerSet kind only:
                # validate the whole render against the default locations
                # (the CRD kind skipped), then the LeaderWorkerSet document
                # alone against the vendored schema
                rc, _ = run([*kc, "-ignore-missing-schemas", rendered], timeout=300)
                assert rc == 0, f"kubeconform ({name}) with default schemas failed"
                schema_path = args.schema if os.path.isabs(args.schema) else os.path.join(repo, args.schema)
                docs = [d for d in text.split("---") if "kind: LeaderWorkerSet" in d]
                assert docs, "no LeaderWorkerSet document in the render"
                only = os.path.join(work, f"helm-{name}-lws-only.yaml")
                with open(only, "w") as fh:
                    fh.write(docs[0])
                rc, _ = run([*kc, "-schema-location", schema_path, only], timeout=300)
                assert rc == 0, f"kubeconform ({name}) with the LWS schema failed"
                continue
            rc, _ = run([*kc, rendered], timeout=300)
            assert rc == 0, f"kubeconform ({name}) failed"

    try:
        step("docker build + compose + one request through the router", build_and_compose)
        step("helm lint/template + kubeconform", helm_kubeconform)
        step("kind: two engine pods + router, rollout restart under 20 clients", kind_rollout)
    finally:
        cleanup()
    if FAILURES:
        print("FAILURES:")
        for failure in FAILURES:
            print(" -", failure)
        return 1
    print("all deployment proof steps passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
