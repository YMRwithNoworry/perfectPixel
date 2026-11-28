import unittest

import numpy as np

from perfect_pixel import get_perfect_pixel, process_sprite_sheet
from perfect_pixel.sprite_sheet import _group_component_bounds


class ProcessSpriteSheetTests(unittest.TestCase):
    def test_splits_components_and_returns_transparent_16_by_16_textures(self):
        sheet = np.zeros((24, 40, 4), dtype=np.uint8)
        sheet[2:10, 3:9] = (220, 40, 30, 255)
        sheet[12:22, 25:31] = (20, 80, 230, 255)

        sprites = process_sprite_sheet(sheet)

        self.assertEqual(len(sprites), 2)
        for sprite in sprites:
            self.assertEqual(sprite.shape, (16, 16, 4))
            self.assertEqual(sprite.dtype, np.uint8)
            self.assertTrue(np.any(sprite[..., 3] > 0))
            self.assertTrue(np.any(sprite[..., 3] == 0))
        self.assertTrue(np.any(np.all(sprites[0][..., :3] == (220, 40, 30), axis=2)))
        self.assertTrue(np.any(np.all(sprites[1][..., :3] == (20, 80, 230), axis=2)))

    def test_filters_small_isolated_components(self):
        sheet = np.zeros((12, 20, 4), dtype=np.uint8)
        sheet[1:5, 1:5] = (100, 120, 140, 255)
        sheet[8, 15] = (255, 255, 255, 255)

        sprites = process_sprite_sheet(sheet)

        self.assertEqual(len(sprites), 1)
        self.assertTrue(np.any(np.all(sprites[0][..., :3] == (100, 120, 140), axis=2)))

    def test_respects_alpha_threshold_and_custom_size(self):
        sheet = np.zeros((12, 12, 4), dtype=np.uint8)
        sheet[1:5, 1:5] = (10, 20, 30, 255)
        sheet[8:10, 8:10] = (40, 50, 60, 2)

        sprites = process_sprite_sheet(sheet, target_size=8, alpha_threshold=8)

        self.assertEqual(len(sprites), 1)
        self.assertEqual(sprites[0].shape, (8, 8, 4))

    def test_diagonal_components_are_split_and_ordered(self):
        sheet = np.zeros((10, 10, 4), dtype=np.uint8)
        sheet[1:3, 1:3] = (200, 20, 10, 255)
        sheet[3:5, 3:5] = (10, 20, 200, 255)

        sprites = process_sprite_sheet(sheet)

        self.assertEqual(len(sprites), 2)
        self.assertTrue(np.any(np.all(sprites[0][..., :3] == (200, 20, 10), axis=2)))
        self.assertTrue(np.any(np.all(sprites[1][..., :3] == (10, 20, 200), axis=2)))

    def test_returns_empty_list_for_transparent_sheet(self):
        sheet = np.zeros((5, 7, 4), dtype=np.uint8)

        self.assertEqual(process_sprite_sheet(sheet), [])

    def test_groups_detached_accents_with_nearest_sprite_body(self):
        mask = np.zeros((24, 60), dtype=bool)
        mask[6:18, 5:17] = True
        mask[3:5, 7:10] = True
        mask[6:18, 40:52] = True

        boxes = _group_component_bounds(mask, min_area=1)

        self.assertEqual(boxes, [(3, 18, 5, 17), (6, 18, 40, 52)])

    def test_requires_rgba_image(self):
        with self.assertRaises(ValueError):
            process_sprite_sheet(np.zeros((8, 8, 3), dtype=np.uint8))

    def test_solid_rgb_input_falls_back_without_grid_detection_crash(self):
        image = np.full((8, 8, 3), 90, dtype=np.uint8)

        width, height, output = get_perfect_pixel(image)

        self.assertIsNone(width)
        self.assertIsNone(height)
        np.testing.assert_array_equal(output, image)

    def test_pixelation_samples_rgba_channels_together(self):
        image = np.zeros((8, 8, 4), dtype=np.uint8)
        image[..., :3] = (50, 80, 100)
        image[:4, :4, 3] = 255
        image[4:, 4:, 3] = 128

        width, height, output = get_perfect_pixel(image, grid_size=(4, 4), fix_square=False)

        self.assertEqual(output.shape, (height, width, 4))
        expected_alpha = np.repeat(
            np.repeat(np.array([[255, 0], [0, 128]], dtype=np.uint8), 2, axis=0),
            2,
            axis=1,
        )
        np.testing.assert_array_equal(output[..., 3], expected_alpha)


if __name__ == "__main__":
    unittest.main()
