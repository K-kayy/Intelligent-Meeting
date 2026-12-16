import base64
import binascii

import cv2
import numpy as np
import streamlit as st


_BROWSER_CAMERA = st.components.v2.component(
    "meeting_browser_camera",
    html="""
    <div class="camera-preview">
      <div class="video-shell">
        <video
          id="camera-video"
          autoplay
          muted
          playsinline
          aria-label="Live preview from this device camera"
        ></video>
        <canvas id="face-overlay"></canvas>
      </div>
      <canvas id="camera-canvas" hidden></canvas>
      <p id="camera-status" role="status">Starting camera...</p>
      <button id="camera-start" type="button" hidden>Allow camera</button>
    </div>
    """,
    css="""
    .camera-preview {
      display: grid;
      gap: 0.5rem;
    }

    .video-shell {
      position: relative;
      width: 100%;
      max-width: 640px;
      aspect-ratio: 4 / 3;
      overflow: hidden;
      border-radius: var(--st-base-radius);
      background: var(--st-secondary-background-color);
    }

    video {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: cover;
      background: var(--st-secondary-background-color);
      border-radius: var(--st-base-radius);
      transform: scaleX(-1);
    }

    #face-overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }

    p {
      margin: 0;
      color: var(--st-text-color);
      font-size: 0.875rem;
    }

    button {
      width: fit-content;
      min-height: 2.25rem;
      padding: 0.45rem 0.9rem;
      border: 1px solid var(--st-primary-color);
      border-radius: var(--st-base-radius);
      background: var(--st-primary-color);
      color: white;
      font-weight: 600;
      cursor: pointer;
    }
    """,
    js="""
    export default function(component) {
      const { parentElement, setTriggerValue } = component;
      const video = parentElement.querySelector("#camera-video");
      const canvas = parentElement.querySelector("#camera-canvas");
      const overlay = parentElement.querySelector("#face-overlay");
      const status = parentElement.querySelector("#camera-status");
      const startButton = parentElement.querySelector("#camera-start");
      if (!video || !canvas || !overlay || !status || !startButton) return;

      let controller = parentElement.__faceCameraController;
      if (!controller) {
        controller = {
          started: false,
          stopped: false,
          sending: false,
          lastSentAt: 0,
          timer: null,
          stream: null,
          setTriggerValue,
        };
        parentElement.__faceCameraController = controller;
      }
      controller.setTriggerValue = setTriggerValue;

      const stop = () => {
        controller.stopped = true;
        clearTimeout(controller.timer);
        if (controller.stream) {
          controller.stream.getTracks().forEach((track) => track.stop());
          controller.stream = null;
        }
        video.srcObject = null;
        delete parentElement.__faceCameraController;
      };

      const drawOverlay = () => {
        if (!video.videoWidth || !video.videoHeight) return;
        overlay.width = Math.round(overlay.clientWidth);
        overlay.height = Math.round(overlay.clientHeight);
        const context = overlay.getContext("2d");
        context.clearRect(0, 0, overlay.width, overlay.height);
        const frameWidth = 480;
        const frameHeight = Math.round(
          video.videoHeight * frameWidth / video.videoWidth
        );
        const scale = Math.max(
          overlay.width / frameWidth,
          overlay.height / frameHeight
        );
        const renderedWidth = frameWidth * scale;
        const renderedHeight = frameHeight * scale;
        const cropX = (renderedWidth - overlay.width) / 2;
        const cropY = (renderedHeight - overlay.height) / 2;
        const boxes = component.data?.boxes ?? [];

        context.lineWidth = 3;
        context.font = "600 14px sans-serif";
        context.textBaseline = "bottom";
        for (const box of boxes) {
          const [x, y, w, h, label, color] = box;
          const width = w * scale;
          const height = h * scale;
          const left = overlay.width - (x * scale - cropX) - width;
          const top = y * scale - cropY;
          const stroke = color === "green" ? "#16a34a" : "#dc2626";
          context.strokeStyle = stroke;
          context.fillStyle = stroke;
          context.strokeRect(left, top, width, height);
          const labelTop = Math.max(0, top - 24);
          context.fillRect(
            left,
            labelTop,
            context.measureText(label).width + 12,
            24
          );
          context.fillStyle = "#ffffff";
          context.fillText(label, left + 6, labelTop + 18);
        }
      };

      const captureFrame = () => {
        if (controller.stopped) return;

        const now = Date.now();
        if (
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          !controller.sending &&
          now - controller.lastSentAt >= 1200
        ) {
          controller.lastSentAt = now;
          controller.sending = true;
          const width = Math.min(video.videoWidth, 480);
          const height = Math.round(video.videoHeight * width / video.videoWidth);
          canvas.width = width;
          canvas.height = height;
          canvas.getContext("2d").drawImage(video, 0, 0, width, height);
          canvas.toBlob((blob) => {
            if (!blob || controller.stopped) {
              controller.sending = false;
              return;
            }
            blob.arrayBuffer().then((buffer) => {
              if (!controller.stopped) {
                const bytes = new Uint8Array(buffer);
                let binary = "";
                for (const byte of bytes) {
                  binary += String.fromCharCode(byte);
                }
                controller.setTriggerValue("frame", btoa(binary));
              }
              controller.sending = false;
            }).catch(() => {
              controller.sending = false;
              status.textContent = "Could not read the camera frame. Reload to retry.";
            });
          }, "image/jpeg", 0.65);
        }

        controller.timer = setTimeout(captureFrame, 250);
      };

      const startCamera = () => {
        if (controller.started) return;
        controller.started = true;
        startButton.hidden = true;

        if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
          status.textContent =
            "Camera access requires HTTPS. Open https://192.168.100.172:8501 and allow camera permission.";
          startButton.hidden = false;
          startButton.textContent = "Retry camera";
          return;
        }

        status.textContent = "Starting camera... Allow permission if the browser asks.";
        navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "user",
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
          audio: false,
        }).then((stream) => {
          if (controller.stopped) {
            stream.getTracks().forEach((track) => track.stop());
            return;
          }
          controller.stream = stream;
          video.srcObject = stream;
          status.textContent = "Camera is ready. Face recognition is running.";
          return video.play();
        }).then(() => {
          if (!controller.stopped) captureFrame();
        }).catch((error) => {
          controller.started = false;
          startButton.hidden = false;
          startButton.textContent = "Allow camera";
          if (error && error.name === "NotAllowedError") {
            status.textContent =
              "Camera permission was denied. Allow Camera in browser settings, then tap Allow camera.";
          } else if (error && error.name === "NotFoundError") {
            status.textContent = "No camera was found on this device.";
          } else {
            status.textContent =
              "Could not access this device camera. Check HTTPS and camera permission.";
          }
        });
      };

      startButton.onclick = () => {
        controller.started = false;
        startCamera();
      };

      drawOverlay();
      video.onloadedmetadata = () => {
        drawOverlay();
      };
      startCamera();

      return stop;
    }
    """,
)


def browser_camera_frame(
    key: str,
    boxes: list[tuple[int, int, int, int, str, tuple[int, int, int]]] | None = None,
) -> np.ndarray | None:
    component_boxes = []
    for x, y, w, h, label, color in boxes or []:
        component_boxes.append([x, y, w, h, label, "green" if color == (0, 255, 0) else "red"])

    result = _BROWSER_CAMERA(
        key=key,
        height=420,
        data={"boxes": component_boxes},
        on_frame_change=lambda: None,
    )
    payload = result.frame
    if not isinstance(payload, str) or not payload:
        return None

    try:
        image_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        st.error("Could not read the camera frame. Reload the page and try again.")
        return None

    frame = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if frame is None:
        st.error("Could not read the camera frame. Reload the page and try again.")
        return None
    return frame
