# Face Check — browser demo

An interactive prototype that explores face similarity using a camera and an ID photograph. Capture the person, show the ID photo, and compare the two images in the browser.

**[Try the live demo](https://face-check-demo.husheddepot34.chatgpt.site)** · [Python desktop version](https://github.com/Rod-Vadar/id-face-check)

## What it does

- Shows a live camera preview and a green indicator when one face is detected.
- Guides the operator through capturing the person and the ID photograph.
- Compares face embeddings and displays a similarity score and a simple demo result.
- Runs model inference on the visitor's device using WebAssembly.

This project is a **demonstration, not an identity-verification or access-control system**. The score is cosine similarity, not a probability. The 0.363 threshold is illustrative and has not been validated for this application. The prototype does not authenticate ID documents or check liveness; do not use its result to make security or access decisions.

## Engineering highlights

- **Browser ML:** ONNX Runtime Web inference on the WebAssembly CPU backend.
- **Computer vision:** face detection, landmark alignment, embedding extraction and cosine similarity.
- **Web development:** camera permissions, live capture workflow and user feedback in HTML, CSS and JavaScript.
- **Model integrity:** recognition model downloaded from a pinned commit and checked against its SHA-256 hash.
- **Privacy-conscious design:** local inference without uploading camera images or embeddings.

See the [Python desktop prototype](https://github.com/Rod-Vadar/id-face-check) for the related OpenCV/Tkinter implementation and its camera and detection failure-handling tests.

## How it works

1. The browser requests camera permission and captures frames locally.
2. OpenCV's YuNet ONNX model detects a face and five landmarks.
3. The app aligns the face and uses the SFace ONNX model to create an embedding.
4. The two embeddings are compared with cosine similarity using JavaScript.

The interface is built with HTML, CSS and JavaScript. [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) runs both models through its WebAssembly CPU backend. The browser downloads the larger recognition model from a pinned commit in the desktop repository and verifies its SHA-256 hash before loading it. The first download is approximately 39 MB.

## Privacy

The app does not upload camera images or face embeddings: image processing and comparison happen in the browser. The browser does download the page, runtime and models; GitHub receives a normal download request for SFace, including the visitor's IP address. The app does not provide an image upload endpoint. Camera frames and embeddings remain in browser memory during the session; resetting or closing the page is not a guarantee of secure erasure.

## Run locally

You need a modern browser with WebAssembly and camera support, plus an internet connection for the recognition model. Serve the `dist` folder over localhost instead of opening the HTML file directly:

```powershell
cd dist
python -m http.server 8000
```

Open <http://localhost:8000>, allow camera access, and follow the on-screen steps. For other devices or deployed sites, camera access generally requires HTTPS. The app has been exercised in Microsoft Edge with a simulated camera; behaviour and performance on other browsers and devices may differ.

## Project structure

```text
dist/
  index.html              Application interface
  style.css, feedback.css Styling and capture feedback
  app.js                  Camera workflow and model processing
  face_detection_*.onnx   YuNet face detector
  ort*.mjs, *.wasm        ONNX Runtime Web browser files
third-party-licenses/     Model and runtime licence texts
```

## Credits

- [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache 2.0).
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT), version 1.23.2.

Their licence texts are included in `third-party-licenses`. The SFace model is downloaded from the linked desktop repository and is not bundled in this repository.
