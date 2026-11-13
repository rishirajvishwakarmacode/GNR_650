# Datasheet: dogs_v1

- Images: **93** (train 87, val 6)
- Sources: {'coco': 20, 'oxford_pets': 25, 'stanford_dogs': 23, 'tsinghua_dogs': 25}
- Breeds (from source labels): 52
- Action buckets (from VLM `action` field): {'standing': 28, 'sitting': 20, 'lying': 20, 'other': 16, 'running': 4, 'eating': 2, 'catching': 1, 'jumping': 1, 'walking': 1}
- Caption vocabulary: 647 words (261 seen at least the minimum number of times)
- TA-style prompt word coverage: 0.6064

## Captions per type

| type | count | mean words | p5 | p95 |
|---|---|---|---|---|
| short | 266 | 7.29 | 5 | 10 |
| medium | 89 | 18.81 | 15 | 23 |
| long | 89 | 30.1 | 22 | 39 |
| template | 89 | 9.29 | 6 | 13 |
| human | 57 | 9.95 | 8 | 13 |

## Items removed per stage

- **ingest**: {'grayscale': 4, 'too_small': 1}
- **dedup_hash**: {}
- **detect**: {}
- **crop**: {'dog_cut_off': 7, 'dog_too_small': 7, 'no_dog': 5}
- **score**: {}
- **select**: {'not_photo': 26, 'low_aesthetic': 12, 'blurry': 4}
- **caption**: {}
- **export**: {'captions_misaligned': 1}

## Prompt words that are rare or missing in captions

{'street': 0, 'swimming': 0, 'lake': 0, 'stick': 0, 'bowl': 0, 'husky': 0, 'truck': 0, 'sweater': 0, 'porch': 0, 'yard': 0, 'pool': 0, 'sunset': 0, 'mud': 0, 'sun': 0, 'river': 0, 'toward': 0, 'tug': 0, 'war': 0, 'together': 1, 'carrying': 1, 'rain': 1, 'bench': 2, 'trying': 2, 'catch': 2, 'jumping': 2, 'playing': 2, 'tree': 2, 'basket': 2, 'along': 2, 'catching': 3, 'park': 3, 'next': 3, 'back': 3, 'rope': 3, 'sleeping': 4, 'road': 4, 'sidewalk': 4}
