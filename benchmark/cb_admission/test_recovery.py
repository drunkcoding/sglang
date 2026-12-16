import unittest

from recovery import analyze


class TestRecovery(unittest.TestCase):
    def test_equal_tokens_still_recomputed(self):
        data = {k: dict(tokens=24, output_hash=k, retractions=0) for k in ("a", "b")}
        control = analyze(data, "", None)
        forced = {**data, "b": dict(data["b"], retractions=1)}
        decode = "Decode batch, #running-req: 2,\n"
        event = "Testing retraction. #retracted_reqs: 1, #new_tokens_gained: 26\n"
        log = (
            "#new-token: 48,\n"
            + decode
            + event
            + "#new-token: 24, #replay-token: 2,\n"
            + decode
        )
        result = analyze(forced, log, control)
        distributed = log.replace(
            event, "".join(f"[TP{i} PID77] {event}" for i in (2, 0, 1, 3))
        )
        self.assertEqual(analyze(forced, distributed, control), result)
        with self.assertRaises(RuntimeError):
            analyze(forced, distributed + "[TP0 PID77] " + event, control)
        self.assertEqual(result["post_retraction_prefill_rows"], 26)
        self.assertTrue(all(result["matched"].values()))
        self.assertEqual(result["verdict"], "recomputed")
        for invalid in (
            log + event,
            log.replace("gained: 26", "gained: 0"),
            log.replace("48", "42"),
        ):
            with self.assertRaises(RuntimeError):
                analyze(forced, invalid, control)
