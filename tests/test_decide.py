import tempfile, unittest
from rakhsh import Registry

DATA = [("سلام", "no-llm"), ("ساعت چنده", "no-llm"), ("ممنون", "no-llm"),
        ("این ایمیل را خلاصه کن", "small-llm"), ("این متن را ترجمه کن", "small-llm"), ("غلط املایی را درست کن", "small-llm"),
        ("یک استراتژی بازاریابی پنج ساله برای استارتاپ بنویس", "large-llm"),
        ("این قرارداد حقوقی را تحلیل و ریسک‌ها را بگو", "large-llm"), ("معماری یک سیستم توزیع‌شده را طراحی کن", "large-llm")]


class TestDecider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry(tempfile.mkdtemp())
        cls.d = cls.reg.create_decider("router", ["no-llm", "small-llm", "large-llm"], "ordinal", "route prompts")
        cls.d.teach([{"text": t, "label": l} for t, l in DATA])

    def test_few_shot_routing(self):
        self.assertEqual(self.d.decide("سلام خوبی")["label"], "no-llm")
        self.assertEqual(self.d.decide("این پاراگراف را ترجمه کن")["label"], "small-llm")

    def test_has_confidence_and_evidence(self):
        r = self.d.decide("یک برنامه تجاری کامل طراحی کن")
        self.assertIn("confidence", r); self.assertIn("evidence", r)

    def test_persistence(self):
        self.d.save()
        d2 = Registry(self.reg.home).decider("router")
        self.assertEqual(d2.decide("سلام")["label"], self.d.decide("سلام")["label"])

    def test_bad_labels(self):
        from rakhsh import RakhshError
        with self.assertRaises(RakhshError):
            self.reg.create_decider("bad", ["a"])

    def test_bigrams_signed_compact_and_zero_forgetting_teach(self):
        import pathlib
        from rakhsh import Decider, DeciderConfig, FeaturizerConfig
        cfg = DeciderConfig(
            featurizer=FeaturizerConfig(dim=1024, use_bigrams=True, signed_hash=True),
            hidden=32, batch_size=8, fit_steps=80, input_dropout=0.1, max_protos=12,
        )
        d = Decider("compact", ["no-llm", "small-llm", "large-llm"], "ordinal", cfg=cfg)
        d.workdir = pathlib.Path(tempfile.mkdtemp())
        d.teach([{"text": t, "label": l} for t, l in DATA * 3], refit=False)
        d.fit()
        d.save(include_examples=False, quantize_f16=True)

        d2 = Decider.load(d.workdir)
        self.assertTrue(d2._pretrained)
        self.assertEqual(d2.examples, [])
        self.assertEqual(d2.decide("سلام خوبی")["label"], "no-llm")
        self.assertEqual(d2.decide_batch(["سلام", "این متن را ترجمه کن"])[0]["label"], "no-llm")

        # online teach on a compact pretrained decider adapts without forgetting earlier classes
        d2.teach([{"text": "کد پایتون دیباگ کن", "label": "large-llm"}])
        self.assertEqual(d2.decide("کد پایتون دیباگ کن")["label"], "large-llm")
        self.assertEqual(d2.decide("سلام")["label"], "no-llm")


if __name__ == "__main__":
    unittest.main()
