# Face Database (Simple Format)

Store known people images in this folder so `/image` can compare uploaded faces.

Use either structure:

1. Folder per person:

```text
dataset/face_db/
  john_doe/
    img1.jpg
    img2.jpg
  priya_sharma/
    sample.png
```

2. Flat files (name from filename):

```text
dataset/face_db/
  john_doe.jpg
  priya_sharma.png
```

Notes:

- Keep one clear face per image for better matching.
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- Restart backend after adding new face images.
