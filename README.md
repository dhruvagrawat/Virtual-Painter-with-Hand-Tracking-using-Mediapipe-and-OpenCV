# Virtual Painter: draw in the air with hand tracking

Hold your hand up to the webcam and draw with your index finger. MediaPipe tracks your hand,
and OpenCV paints your strokes onto a canvas laid over the live video.

## How it works

```
webcam frame ─► mirror ─► MediaPipe Hands ─► wrist + index-fingertip landmarks
                                                   │
                       finger extended? (fingertip far enough from wrist)
                             │ yes                        │ no
                draw a line from the last point     lift the "pen"
                             └────────────► canvas ◄──────┘
                                              │
                         blend canvas over the frame (50 %) ─► window
```

- **Pen down:** index finger stretched out (fingertip more than 40 px from the wrist) and above the bottom strip of the frame
- **Pen up:** curl your finger in, or move it to the bottom of the frame
- Strokes are red, 5 px wide; press **q** to quit

## Run it

```bash
pip install opencv-python mediapipe numpy
python VirtualPainter.py
```

Needs Python 3 and a webcam. It runs in real time on modest laptops.

## Ideas to extend it

- A colour palette at the top of the frame, picked by hovering a finger
- An eraser gesture (two fingers up)
- Save the canvas as a PNG
