# Evaluation: VIRAT_S_000002.mp4 (run 20261210-151453_VIRAT_S_000002)

1513 indexed frames; GT: 7 persons, 1 vehicle(s).

## Perception (IoU >= 0.5)

| variant | class | precision | recall | F1 | MOTA | IDF1 | ID switches | pred ids | pred ids / GT person |
|---|---|---|---|---|---|---|---|---|---|
| raw | person | 0.904 | 0.603 | 0.723 | 0.527 | 0.420 | 86 | 71 | 10.430 |
| raw | vehicle | 0.965 | 0.979 | 0.972 | 0.943 | 0.972 | 0 | 3 | 1.000 |
| confirmed | person | 0.909 | 0.594 | 0.719 | 0.527 | 0.423 | 59 | 41 | 6.860 |
| confirmed | vehicle | 0.972 | 0.979 | 0.975 | 0.950 | 0.975 | 0 | 2 | 1.000 |
| stitched | person | 0.909 | 0.594 | 0.719 | 0.529 | 0.490 | 42 | 18 | 4.140 |
| stitched | vehicle | 0.972 | 0.979 | 0.975 | 0.950 | 0.975 | 0 | 2 | 1.000 |

## Alerts per rule

| rule | reference | system | alerts | GT episodes | TP | FP (dup) | FN | precision | recall | F1 | mean TTD s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | human activity labels | live (YOLO) | 3 | 3 | 3 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | -0.378 |
| B01 | human activity labels | oracle (GT tracks) | 3 | 3 | 3 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | -0.579 |
| B01 | oracle rules on GT tracks | live (YOLO) | 3 | 3 | 3 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | 0.200 |
| B02 | oracle rules on GT tracks | live (YOLO) | 7 | 2 | 2 | 5 (5) | 0 | 0.286 | 1.000 | 0.444 | 3.804 |
| B03 | oracle rules on GT tracks | live (YOLO) | 1 | 1 | 1 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | 7.407 |
| B04 | oracle rules on GT tracks | live (YOLO) | 0 | 0 | 0 | 0 (0) | 0 | – | – | – | – |
| B05 | oracle rules on GT tracks | live (YOLO) | 0 | 0 | 0 | 0 (0) | 0 | – | – | – | – |

## Loitering threshold sweep (B01 vs human labels)

| loiter_s | system | GT episodes | alerts | TP | FP | FN | precision | recall | F1 | mean TTD s |
|---|---|---|---|---|---|---|---|---|---|---|
| 30 | YOLO tracks | 3 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.446 |
| 30 | GT tracks | 3 | 2 | 2 | 0 | 1 | 1.000 | 0.667 | 0.800 | -0.501 |
| 45 | YOLO tracks | 3 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.579 |
| 45 | GT tracks | 3 | 2 | 2 | 0 | 1 | 1.000 | 0.667 | 0.800 | -0.501 |
| 60 | YOLO tracks | 3 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 | -0.378 |
| 60 | GT tracks | 3 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 | -0.579 |
| 90 | YOLO tracks | 2 | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 33.400 |
| 90 | GT tracks | 2 | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 | 32.899 |
| 120 | YOLO tracks | 2 | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.167 |
| 120 | GT tracks | 2 | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | -0.034 |
| 150 | YOLO tracks | 2 | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | 0.167 |
| 150 | GT tracks | 2 | 1 | 1 | 0 | 1 | 1.000 | 0.500 | 0.667 | -0.034 |

## Replay consistency (alerts per rule)

- live run: {'B01': 3, 'B02': 7, 'B03': 1, 'B04': 0, 'B05': 0}
- YOLO tracks replayed through the rules: {'B01': 3, 'B02': 7, 'B03': 1, 'B04': 0, 'B05': 0}
- GT tracks (oracle): {'B01': 3, 'B02': 2, 'B03': 1, 'B04': 0, 'B05': 0}
