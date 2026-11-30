"""The single source of truth for class order (ATI 2026 brief, Track 1: 0 Healthy, 1 Black Rot, 2 Esca, 3 Leaf Blight).

Never derive the order from folder names (torchvision ImageFolder sorts them alphabetically, which gives a
different order on GVLiD) or from metadata.json (its Disease_Type disagrees with the folders).
"""
CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

PROB_COLUMNS = [f"prob_{name}" for name in CLASS_NAMES]
# Required by the brief for the prediction CSV, in this order.
PRED_COLUMNS = ["sample_id", "true_label", "pred_label", *PROB_COLUMNS, "domain_device", "domain_lighting"]
