import types
import torch
import torch.nn as nn
from src.neuralese_engine import MotorNeuralese

class _ModeloTransformerEstandarMock(nn.Module):
    """Simula un AutoModelForCausalLM moderno (Qwen, Llama, Mistral) sin num_steps ni latent_states."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 48):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, output_hidden_states: bool = False):
        h0 = self.embed(input_ids)
        h1 = torch.tanh(self.proj(h0))
        return types.SimpleNamespace(hidden_states=(h0, h1) if output_hidden_states else None)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16, do_sample: bool = False, pad_token_id: int = 0):
        extra = torch.tensor([[7, 8, 9]], dtype=input_ids.dtype, device=input_ids.device).expand(input_ids.size(0), -1)
        return torch.cat([input_ids, extra], dim=1)

class _BatchMock(dict):
    def to(self, device):
        return self

class _TokenizerMock:
    pad_token = "<pad>"
    eos_token = "<eos>"
    eos_token_id = 0

    def __call__(self, textos, return_tensors="pt", padding=False, truncation=True, max_length=512):
        if isinstance(textos, str):
            textos = [textos]
        seqs = [[((ord(c) + i) % 120) + 1 for i, c in enumerate(t[:16])] or [1] for t in textos]
        max_len = max(len(s) for s in seqs)
        padded = [s + [0] * (max_len - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
        return _BatchMock({
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        })

    def decode(self, ids, skip_special_tokens=True):
        return "Respuesta sintetizada agnostica"

def _crear_motor_mock(hidden_size: int = 48) -> MotorNeuralese:
    motor = MotorNeuralese.__new__(MotorNeuralese)
    motor.perfil_hw = {"dispositivo": "cpu", "steps_default": 4, "batch_ingesta": 2, "dtype_banco": torch.float16}
    motor.model_id = "Qwen/Qwen3-8B-Mock"
    motor.device = "cpu"
    motor.tokenizer = _TokenizerMock()
    motor.model = _ModeloTransformerEstandarMock(hidden_size=hidden_size).eval()
    return motor

def test_motor_neuralese_soporta_transformer_estandar_sin_num_steps():
    torch.manual_seed(7)
    motor = _crear_motor_mock(hidden_size=48)

    res = motor.pensar_latente("Consulta sobre memoria GPU Blackwell", num_steps=8)
    assert res["vector"].shape == (96,)  # 2 * hidden_size (48 * 2)
    assert res["tokens_generados"] == 0

    docs = [
        "src/layer_probe.py: Escaner agnostico de profundidad relativa",
        "src/onp_bridge.py: Puente anti-alucinacion con umbral 0.75",
        "src/calibrador_cartuchos.py: Calibracion nativa multi-modelo",
    ]
    banco = motor.pensar_lote_latente(docs, num_steps=6)
    assert banco.shape == (3, 96)

    enjambre = motor.pensar_enjambre_multihop("umbral anti alucinacion", banco, docs_texto=docs, top_k=2)
    assert len(enjambre["indices"]) == 2
    assert enjambre["tokens_generados"] == 0

    resp, origen = motor.sintetizar_respuesta("Que hace ONPBridge?", docs[:1])
    assert resp == "Respuesta sintetizada agnostica"
    assert origen == "neuralese-core"