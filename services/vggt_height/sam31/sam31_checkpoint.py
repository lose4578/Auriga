"""Map the published checkpoint to text-only or interactive image inference."""


def checkpoint_state(checkpoint, *, text_only=False):
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint_state_must_be_a_dictionary")
    state = {}
    for name, value in checkpoint.items():
        if not isinstance(name, str):
            raise ValueError("checkpoint_key_must_be_a_string")
        if name.startswith("detector."):
            target = name.removeprefix("detector.")
            state[target] = value
            if not text_only and target.startswith("backbone.vision_backbone.interactive_convs."):
                state[target.replace("backbone.vision_backbone.interactive_convs.",
                                     "backbone.vision_backbone.sam2_convs.", 1)] = value
        elif not text_only:
            if name == "tracker.model.interactivity_no_mem_embed":
                state["inst_interactive_predictor.model.no_mem_embed"] = value
            elif name.startswith("tracker.model.interactive_sam_prompt_encoder."):
                state[name.replace("tracker.model.interactive_sam_prompt_encoder.",
                                   "inst_interactive_predictor.model.sam_prompt_encoder.", 1)] = value
            elif name.startswith("tracker.model.interactive_sam_mask_decoder."):
                state[name.replace("tracker.model.interactive_sam_mask_decoder.",
                                   "inst_interactive_predictor.model.sam_mask_decoder.", 1)] = value
            elif name.startswith("tracker."):
                state[name.replace("tracker.", "inst_interactive_predictor.model.", 1)] = value
    return state
