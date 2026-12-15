# Learnings

## Dec 14

- A 30-question check scored 100% on defect type. The base model was answering "crazing" for everything and the first ten test images are all crazing. On the full 270 images it scored 18.5%. Lesson: a tiny, ordered sample can say anything.
- After fine-tuning, location accuracy (27.0%) was below always answering "center" (38.5%). Without the majority baseline I would have reported 14.8% to 27.0% as an improvement. Lesson: compare with the dumbest possible baseline, not only with the model before.
- The model almost never answers "top-left" or "top-right". With little real signal it falls back on the more common answers. My loss also covers the prompt tokens, which dilutes the answer; masking the prompt is the next experiment.
