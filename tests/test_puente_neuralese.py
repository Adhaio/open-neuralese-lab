import torch
from src.neuralese_engine import PuenteNeuralese


def test_puente_neuralese_dimensiones_y_rango():
    puente = PuenteNeuralese(dim_in=10560, hidden_dim=128)
    puente.eval()
    lote = torch.randn(4, 10560)
    with torch.no_grad():
        logits = puente(lote)
        probs = torch.sigmoid(logits)
    assert logits.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_puente_neuralese_aprende_separacion_lineal_sin_tokens():
    torch.manual_seed(7)
    puente = PuenteNeuralese(dim_in=32, hidden_dim=16)
    opt = torch.optim.AdamW(puente.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    X = torch.randn(80, 32)
    Y = (X[:, 0] + X[:, 1] > 0).float()

    for _ in range(80):
        puente.train()
        opt.zero_grad()
        loss = loss_fn(puente(X), Y)
        loss.backward()
        opt.step()

    puente.eval()
    with torch.no_grad():
        acc = ((torch.sigmoid(puente(X)) > 0.5).float() == Y).float().mean().item()
    assert acc >= 0.95
