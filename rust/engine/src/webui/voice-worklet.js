// AudioWorklet processors for the Studio voice features, served at
// /studio/voice-worklet.js with its own strict policy (see webui.rs).
// Two processors are registered from this one module:
//   fllm-capture  - dictation: forwards each 128-sample block unchanged
//   fllm-live     - live conversation: forwards each 128-sample block unchanged
// Both only forward; all resampling, levels and turns live in the page.
class FllmForwarder extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor('fllm-capture', FllmForwarder);
registerProcessor('fllm-live', FllmForwarder);
