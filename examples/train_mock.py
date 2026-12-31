"""Stand-in trainer for examples/train_recipe.glm.

A real project would replace this with its training script; gloam only needs it to
read the config file and print metric lines like `epoch 1 loss 0.5123`.
"""
import json
import sys
import time

with open(sys.argv[1], encoding="utf-8") as handle:
    config = json.load(handle)

epochs = int(config.get("epochs", 3))
loss = 1.0
for epoch in range(1, epochs + 1):
    loss *= 0.7
    print(f"epoch {epoch} loss {loss:.4f}")
    time.sleep(0.01)
