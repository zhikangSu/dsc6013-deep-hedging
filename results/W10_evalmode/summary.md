# Batch norm in training mode at evaluation against re-estimated statistics

Batch 256, constant learning rate 0.005 for 12,500 steps, then 5,000 steps of decay. Medians over checkpoints at steps 5,000 to 12,500.

| run | seeds | re-estimated | training mode, batches of 256 | ratio (median; max) | after decay: re-estimated / training mode |
|---|---|---|---|---|---|
| exp1, position input | 1 | 1.997 | 2.002 | 1.0023; 1.0031 | 1.960 / 1.960 |
| exp3, position input | 1 | 2.966 | 2.993 | 1.0085; 1.0094 | 2.708 / 2.735 |
| exp4, no position input | 2 | 4.724 | 4.752 | 1.0069; 1.0082 | 4.286 / 4.339; 4.277 / 4.336 |
| exp4, position input | 2 | 4.684 | 4.713 | 1.0051; 1.0070 | 4.258 / 4.298; 4.258 / 4.298 |
| exp5bs, position input | 1 | 4.116 | 4.127 | 1.0028; 1.0028 | 4.033 / 4.050 |
| exp5h, position input | 1 | 3.281 | 3.299 | 1.0053; 1.0061 | 3.128 / 3.148 |
