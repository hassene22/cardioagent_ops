import pytest
import numpy as np
from fastapi.testclient import TestClient
from audio_engine.inference import app as audio_app

def test_sampling_rate_2000hz():
    sr = 2000
    duration = 5
    pcm = np.zeros(sr * duration)
    assert len(pcm) == 10000

def test_shannon_envelope_energy():
    x = np.random.randn(2000)
    sq = x ** 2
    shannon = -sq * np.log(np.maximum(sq, 1e-9))
    assert len(shannon) == 2000
    assert np.all(np.isfinite(shannon))

def test_audio_health_endpoint():
    client = TestClient(audio_app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

