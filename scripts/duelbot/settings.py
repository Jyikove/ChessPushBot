"""Heading-only simulation controller thresholds."""
import math

MATCH_SECONDS = 120.
HOME_HEADING = math.pi
# Try forward first; the remaining angles widen the camera search.
SEARCH_HEADINGS = (0., .42, -.42, .77, -.77)
CAPTURE_DISTANCE_M = .27
CAPTURE_HOLD_S = .73
PUSH_IMPACT_MIN_M_S2 = 1.25
PUSH_IMPACT_DROP_M_S2 = .95
PUSH_TIMEOUT_S = 14.
