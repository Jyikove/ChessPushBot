"""Class IDs for field segmentation masks and model outputs."""

FIELD_CLASSES = (
    "background", "floor", "red_goal", "blue_goal", "red_start",
    "blue_start", "central_placement", "wall",
)
IGNORE_LABEL = 255

# Compact model: five mutually exclusive regions and an independent binary
# wall/floor boundary output. Printed starting strips are ordinary floor.
LITE_FIELD_CLASSES = ("background", "floor", "goal", "wall", "other")
LITE_FROM_LEGACY = (0, 1, 2, 2, 1, 1, 1, 3)
