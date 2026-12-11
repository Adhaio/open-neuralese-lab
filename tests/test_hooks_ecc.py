import io, json, sys
from unittest.mock import patch
from hooks import hook_pre_grep

def test_hook_pre_grep_no_falla_si_servidor_apagado(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"tool_input": {"pattern": "MotorNeuralese"}})))
    with patch("urllib.request.urlopen", side_effect=ConnectionRefusedError()):
        hook_pre_grep.main()
