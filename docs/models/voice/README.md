# Browser voice model

The ONNX graph wraps the [OpenVoice V2 converter](https://huggingface.co/myshell-ai/OpenVoiceV2/tree/main/converter). It uses the posterior mean and stores large weights in int8. The four 256-dimensional conditioning vectors were computed from the character references catalogued in [the workbench](../../../workbench/role_references.json). The browser loads the converter graph and conditioning vectors.

To reproduce the export, install `onnx` in the workbench Python environment, prepare the converter and role references, and run `workbench/export_browser_voice.py`.
