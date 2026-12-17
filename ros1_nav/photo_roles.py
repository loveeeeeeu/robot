"""Strict same-frame role identifiers for an experimental VLM photo decision."""


def parse_photo_roles(value):
    if not isinstance(value, dict):
        return {"scene": "UNKNOWN", "photographer_index": None}
    scene = value.get("photo_scene")
    if scene not in ("PHOTO", "NOT_PHOTO"):
        return {"scene": "UNKNOWN", "photographer_index": None}
    person = value.get("photographer_id")
    if scene == "PHOTO" and person in ("PERSON_1", "PERSON_2") and value.get("camera_evidence") == "VISIBLE":
        return {"scene": "PHOTO", "photographer_index": 0 if person == "PERSON_1" else 1}
    return {"scene": scene, "photographer_index": None}
