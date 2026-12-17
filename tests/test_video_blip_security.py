import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock


def test_video_blip_config_disables_trust_remote_code_by_default():
    captured = {}

    class _DummyPretrainedConfig:
        def __init__(self, **kwargs):
            pass

    class _DummyAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs
            return types.SimpleNamespace(tie_word_embeddings=True, is_encoder_decoder=False)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = _DummyAutoConfig
    fake_transformers.PretrainedConfig = _DummyPretrainedConfig
    fake_tf_utils = types.ModuleType("transformers.utils")
    fake_tf_utils.logging = types.SimpleNamespace(
        get_logger=lambda _: types.SimpleNamespace(info=lambda *a, **kw: None, warning=lambda *a, **kw: None)
    )

    class _DummySubConfig:
        def __init__(self, **kwargs):
            self.hidden_size = 16

    fake_blip = types.ModuleType("transformers.models.blip_2.configuration_blip_2")
    fake_blip.Blip2QFormerConfig = _DummySubConfig
    fake_blip.Blip2VisionConfig = _DummySubConfig

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "evomerge"
        / "modules"
        / "heron"
        / "video_blip"
        / "configuration_video_blip.py"
    )
    fake_cfg_utils = types.ModuleType("transformers.configuration_utils")
    fake_cfg_utils.PretrainedConfig = _DummyPretrainedConfig

    fake_auto = types.ModuleType("transformers.models.auto")
    fake_auto.CONFIG_MAPPING = {}
    fake_modeling_auto = types.ModuleType("transformers.models.auto.modeling_auto")
    fake_modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = {}

    with mock.patch.dict(
        sys.modules,
        {
            "transformers": fake_transformers,
            "transformers.configuration_utils": fake_cfg_utils,
            "transformers.utils": fake_tf_utils,
            "transformers.models": types.ModuleType("transformers.models"),
            "transformers.models.auto": fake_auto,
            "transformers.models.auto.modeling_auto": fake_modeling_auto,
            "transformers.models.blip_2": types.ModuleType("transformers.models.blip_2"),
            "transformers.models.blip_2.configuration_blip_2": fake_blip,
        },
    ):
        spec = importlib.util.spec_from_file_location("test_vblip_cfg", cfg_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.VideoBlipConfig(text_config={"_name_or_path": "attacker/malicious-repo"})

    assert captured["path"] == "attacker/malicious-repo"
    assert captured["kwargs"].get("trust_remote_code") is False
