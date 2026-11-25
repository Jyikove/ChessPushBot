"""Heading-only simulation controller thresholds."""
import math

MATCH_SECONDS = 120.
HOME_HEADING = math.pi
# Try forward first; the remaining angles widen the camera search.
SEARCH_HEADINGS = (0., .42, -.42, .77, -.77)
CAPTURE_DISTANCE_M = .27
CAPTURE_HOLD_S = .73
