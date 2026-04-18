# ReID-Project

This repo is organized as four sibling modules:

- `image_face_feature/`: face detection + recognition/retrieval on images (MTCNN + VGG16 + ArcFace embedding).
- `image_all_feature/`: placeholder for future work (whole-image features).
- `video_face_feature/`: placeholder for future work (video face features).
- `video_all_feature/`: placeholder for future work (whole-video features).

Start here:

```bash
cd image_face_feature
```

Then follow `image_face_feature/README.md`.

Notes for GitHub:

- Large/sensitive runtime outputs are ignored by default (datasets, trained weights, artifacts).
- The ArcFace model pack will be downloaded on demand under `image_face_feature/models/arcface/` when you run the scripts.

