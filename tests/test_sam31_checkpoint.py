import unittest

from services.vggt_height.sam31.sam31_checkpoint import checkpoint_state


class SamCheckpointTests(unittest.TestCase):
    def test_text_only_keeps_detector_weights_without_interactive_aliases(self):
        tensor = object()
        checkpoint = {"detector.backbone.vision_backbone.interactive_convs.0.weight": tensor,
                      "detector.decoder.weight": tensor, "tracker.model.weight": object()}
        state = checkpoint_state(checkpoint, text_only=True)
        self.assertEqual(set(state), {"backbone.vision_backbone.interactive_convs.0.weight", "decoder.weight"})
        self.assertTrue(all(value is tensor for value in state.values()))
        self.assertEqual(len(checkpoint), 3)

    def test_interactive_mode_preserves_existing_checkpoint_mapping(self):
        tensor = object()
        checkpoint = {"detector.backbone.vision_backbone.interactive_convs.0.weight": tensor,
                      "tracker.model.interactivity_no_mem_embed": tensor,
                      "tracker.model.interactive_sam_prompt_encoder.weight": tensor,
                      "tracker.model.interactive_sam_mask_decoder.weight": tensor,
                      "tracker.model.other.weight": tensor}
        state = checkpoint_state(checkpoint)
        self.assertEqual(set(state), {
            "backbone.vision_backbone.interactive_convs.0.weight",
            "backbone.vision_backbone.sam2_convs.0.weight",
            "inst_interactive_predictor.model.no_mem_embed",
            "inst_interactive_predictor.model.sam_prompt_encoder.weight",
            "inst_interactive_predictor.model.sam_mask_decoder.weight",
            "inst_interactive_predictor.model.model.other.weight"})
        self.assertTrue(all(value is tensor for value in state.values()))

    def test_invalid_checkpoint_is_rejected(self):
        for value in (None, [], {1: object()}):
            with self.subTest(value=type(value).__name__), self.assertRaises(ValueError):
                checkpoint_state(value)


if __name__ == "__main__":
    unittest.main()
