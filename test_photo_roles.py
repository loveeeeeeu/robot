import unittest
from ros1_nav.photo_roles import parse_photo_roles


class PhotoRolesTests(unittest.TestCase):
    def test_requires_explicit_scene_role_and_visible_camera(self):
        self.assertEqual(parse_photo_roles({"photo_scene": "PHOTO", "photographer_id": "PERSON_2",
                                            "camera_evidence": "VISIBLE"})["photographer_index"], 1)
        for v in ({}, {"photo_scene": "PHOTO", "photographer_id": "PERSON_3", "camera_evidence": "VISIBLE"},
                  {"photo_scene": "PHOTO", "photographer_id": "PERSON_1", "camera_evidence": "UNKNOWN"},
                  {"photo_scene": "NOT_PHOTO", "photographer_id": "PERSON_1", "camera_evidence": "VISIBLE"}):
            self.assertIsNone(parse_photo_roles(v)["photographer_index"])


if __name__ == "__main__":
    unittest.main()
