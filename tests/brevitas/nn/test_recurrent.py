# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import warnings

from hypothesis import given
import hypothesis.strategies as st
import pytest
import torch

from brevitas.nn import QuantLSTM
from brevitas.nn import QuantRNN
from brevitas.quant_tensor import _unpack_quant_tensor
from brevitas.quant_tensor import QuantTensor
from tests.brevitas.hyp_helper import float_tensor_random_size_st

ATOL = 1e-6


class TestRecurrent:

    @given(
        inp=float_tensor_random_size_st(dims=3, max_size=3),
        hidden_size=st.integers(min_value=1, max_value=3))
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    def test_rnn_quant_disabled_fwd(
            self, inp, hidden_size, batch_first, bidirectional, num_layers, bias):
        inp_size = inp.size(-1)
        m = torch.nn.RNN(
            inp_size,
            hidden_size,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        qm = QuantRNN(
            inp_size,
            hidden_size,
            weight_quant=None,
            bias_quant=None,
            io_quant=None,
            gate_acc_quant=None,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        qm.load_state_dict(m.state_dict())
        ref_out = m(inp)
        out = qm(inp)
        assert torch.isclose(out[0], ref_out[0], atol=ATOL).all()
        assert torch.isclose(out[1], ref_out[1], atol=ATOL).all()

    @given(
        inp=float_tensor_random_size_st(dims=3, max_size=3),
        hidden_size=st.integers(min_value=1, max_value=3))
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    def test_rnn_quant_disabled_fwd_state_dict(
            self, inp, hidden_size, batch_first, bidirectional, num_layers, bias):
        inp_size = inp.size(-1)
        qm = QuantRNN(
            inp_size,
            hidden_size,
            weight_quant=None,
            bias_quant=None,
            io_quant=None,
            gate_acc_quant=None,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        # Test that the brevitas model can be saved/loaded without warning
        with warnings.catch_warnings(record=True) as wlist:
            qm.load_state_dict(qm.state_dict())
            for w in wlist:
                assert "Positional args are being deprecated" not in str(w.message)

    @given(
        inp=float_tensor_random_size_st(dims=3, max_size=3),
        hidden_size=st.integers(min_value=1, max_value=3))
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    def test_lstm_quant_disabled_fwd(
            self, inp, hidden_size, batch_first, bidirectional, num_layers, bias):
        inp_size = inp.size(-1)
        m = torch.nn.LSTM(
            inp_size,
            hidden_size,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        qm = QuantLSTM(
            inp_size,
            hidden_size,
            weight_quant=None,
            io_quant=None,
            gate_acc_quant=None,
            cell_state_quant=None,
            bias_quant=None,
            sigmoid_quant=None,
            tanh_quant=None,
            cat_output_cell_states=True,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        qm.load_state_dict(m.state_dict())
        ref_out = m(inp)
        out = qm(inp)
        # output values
        assert torch.isclose(out[0], ref_out[0], atol=ATOL).all()
        # hidden states
        assert torch.isclose(out[1][0], ref_out[1][0], atol=ATOL).all()
        # cell states
        assert torch.isclose(out[1][1], ref_out[1][1], atol=ATOL).all()

    @given(
        inp=float_tensor_random_size_st(dims=3, max_size=3),
        hidden_size=st.integers(min_value=1, max_value=3))
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    def test_lstm_quant_disabled_fwd_state_dict(
            self, inp, hidden_size, batch_first, bidirectional, num_layers, bias):
        inp_size = inp.size(-1)
        qm = QuantLSTM(
            inp_size,
            hidden_size,
            weight_quant=None,
            io_quant=None,
            gate_acc_quant=None,
            cell_state_quant=None,
            bias_quant=None,
            sigmoid_quant=None,
            tanh_quant=None,
            cat_output_cell_states=True,
            batch_first=batch_first,
            bidirectional=bidirectional,
            num_layers=num_layers,
            bias=bias)
        # Test that the brevitas model can be saved/loaded without warning
        with warnings.catch_warnings(record=True) as wlist:
            qm.load_state_dict(qm.state_dict())
            for w in wlist:
                assert "Positional args are being deprecated" not in str(w.message)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False, 'shared_input_hidden_weights'])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("return_quant_tensor", [True, False])
    def test_quant_rnn_fwd_call(
            self, batch_first, bidirectional, num_layers, bias, return_quant_tensor):
        inp_size = 4
        hidden_size = 5
        inp = torch.randn(2, 3, inp_size)
        m = QuantRNN(
            inp_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
            bias=bias,
            shared_input_hidden_weights=bidirectional == 'shared_input_hidden_weights',
            return_quant_tensor=return_quant_tensor)
        assert m(inp) is not None

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False, 'shared_input_hidden_weights'])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("return_quant_tensor", [True, False])
    @pytest.mark.skip("FIXME: many warnings due to __torch_function__")
    def test_quant_rnn_state_dict(
            self, batch_first, bidirectional, num_layers, bias, return_quant_tensor):
        inp_size = 4
        hidden_size = 5
        m = QuantRNN(
            inp_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
            bias=bias,
            shared_input_hidden_weights=bidirectional == 'shared_input_hidden_weights',
            return_quant_tensor=return_quant_tensor)
        with warnings.catch_warnings(record=True) as wlist:
            m.load_state_dict(m.state_dict())
            for w in wlist:
                assert "Positional args are being deprecated" not in str(w.message)

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False, 'shared_input_hidden_weights'])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("coupled_input_forget_gates", [True, False])
    @pytest.mark.parametrize("return_quant_tensor", [True, False])
    @pytest.mark.parametrize("shared_intra_layer_weight_quant", [True, False])
    @pytest.mark.parametrize("shared_intra_layer_gate_acc_quant", [True, False])
    @pytest.mark.parametrize("shared_cell_state_quant", [True, False])
    def test_quant_lstm_fwd_call(
            self,
            batch_first,
            bidirectional,
            num_layers,
            bias,
            coupled_input_forget_gates,
            return_quant_tensor,
            shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant,
            shared_cell_state_quant):
        inp_size = 4
        hidden_size = 5
        inp = torch.randn(2, 3, inp_size)
        m = QuantLSTM(
            inp_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
            bias=bias,
            coupled_input_forget_gates=coupled_input_forget_gates,
            shared_input_hidden_weights=bidirectional == 'shared_input_hidden_weights',
            shared_intra_layer_weight_quant=shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant=shared_intra_layer_gate_acc_quant,
            shared_cell_state_quant=shared_cell_state_quant,
            cat_output_cell_states=shared_cell_state_quant,
            return_quant_tensor=return_quant_tensor)
        assert m(inp) is not None

    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False, 'shared_input_hidden_weights'])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("coupled_input_forget_gates", [True, False])
    @pytest.mark.parametrize("return_quant_tensor", [True, False])
    @pytest.mark.parametrize("shared_intra_layer_weight_quant", [True, False])
    @pytest.mark.parametrize("shared_intra_layer_gate_acc_quant", [True, False])
    @pytest.mark.parametrize("shared_cell_state_quant", [True, False])
    @pytest.mark.skip("FIXME: many warnings due to __torch_function__")
    def test_quant_lstm_fwd_state_dict(
            self,
            batch_first,
            bidirectional,
            num_layers,
            bias,
            coupled_input_forget_gates,
            return_quant_tensor,
            shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant,
            shared_cell_state_quant):
        inp_size = 4
        hidden_size = 5
        qm = QuantLSTM(
            inp_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
            bias=bias,
            coupled_input_forget_gates=coupled_input_forget_gates,
            shared_input_hidden_weights=bidirectional == 'shared_input_hidden_weights',
            shared_intra_layer_weight_quant=shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant=shared_intra_layer_gate_acc_quant,
            shared_cell_state_quant=shared_cell_state_quant,
            cat_output_cell_states=shared_cell_state_quant,
            return_quant_tensor=return_quant_tensor)
        # Test that the brevitas model can be saved/loaded without warning
        with warnings.catch_warnings(record=True) as wlist:
            qm.load_state_dict(qm.state_dict())
            for w in wlist:
                assert "Positional args are being deprecated" not in str(w.message)

    @pytest.mark.parametrize("return_quant_tensor", [True, False])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("cat_output_cell_states", [True, False])
    @pytest.mark.parametrize("shared_cell_state_quant", [True, False])
    @pytest.mark.xfail(
        reason=
        'TODO: Fix inconsistent return datatypes with num_layers=2, cat_output_cell_states=False, and return_quant_tensor=False'
    )
    def test_quant_lstm_cell_state(
            self,
            return_quant_tensor,
            num_layers,
            bidirectional,
            cat_output_cell_states,
            shared_cell_state_quant):

        if cat_output_cell_states and not shared_cell_state_quant:
            pytest.skip("Concatenating cell states requires shared cell quantizers.")

        inp = torch.randn(1, 3, 5)
        qm = QuantLSTM(
            inp.size(-1),
            8,
            bidirectional=bidirectional,
            num_layers=num_layers,
            return_quant_tensor=return_quant_tensor,
            cat_output_cell_states=cat_output_cell_states,
            shared_cell_state_quant=shared_cell_state_quant)
        out, (h, c) = qm(inp)

        if cat_output_cell_states and (return_quant_tensor or num_layers == 2):
            assert isinstance(c, QuantTensor)
        elif cat_output_cell_states:
            assert isinstance(c, torch.Tensor)
        else:
            assert isinstance(c, list)
            if (return_quant_tensor):
                assert all([isinstance(el, QuantTensor) for el in c])
            else:
                assert all([isinstance(el, torch.Tensor) for el in c])


def _float_and_quant_layers(quant_cls, num_layers, bidirectional, batch_first):
    float_cls = torch.nn.LSTM if quant_cls is QuantLSTM else torch.nn.RNN
    args = {
        'input_size': 5,
        'hidden_size': 7,
        'num_layers': num_layers,
        'bidirectional': bidirectional,
        'batch_first': batch_first}
    disabled = {'weight_quant': None, 'bias_quant': None, 'io_quant': None, 'gate_acc_quant': None}
    if quant_cls is QuantLSTM:
        disabled.update(sigmoid_quant=None, tanh_quant=None, cell_state_quant=None)
    float_layer = float_cls(**args)
    quant_layer = quant_cls(**args, **disabled)
    quant_layer.load_state_dict(float_layer.state_dict())
    return float_layer.eval(), quant_layer.eval()


@pytest.mark.parametrize('batch_first', [True, False])
@pytest.mark.parametrize('bidirectional', [True, False])
@pytest.mark.parametrize('num_layers', [1, 2, 3])
@pytest.mark.parametrize('quant_cls', [QuantRNN, QuantLSTM])
def test_initial_state_matches_float(quant_cls, num_layers, bidirectional, batch_first):
    float_layer, quant_layer = _float_and_quant_layers(
        quant_cls, num_layers, bidirectional, batch_first)
    batch_size, seq_len = 3, 4
    inp = torch.randn((batch_size, seq_len, 5) if batch_first else (seq_len, batch_size, 5))
    state_shape = (num_layers * (2 if bidirectional else 1), batch_size, 7)
    hx = torch.randn(state_shape)
    if quant_cls is QuantRNN:
        expected_out, expected_hx = float_layer(inp, hx)
        out, out_hx = quant_layer(inp, hx)
        assert torch.allclose(out_hx, expected_hx, atol=1e-5)
    else:
        cx = torch.randn(state_shape)
        expected_out, (expected_hx, expected_cx) = float_layer(inp, (hx, cx))
        for args in ((hx, cx), ((hx, cx),)):
            out, (out_hx, out_cx) = quant_layer(inp, *args)
            assert out_hx.shape == expected_hx.shape
            assert torch.allclose(out_hx, expected_hx, atol=1e-5)
            assert torch.allclose(out_cx, expected_cx, atol=1e-5)
    assert torch.allclose(out, expected_out, atol=1e-5)


@pytest.mark.parametrize('return_quant_tensor', [True, False])
@pytest.mark.parametrize('num_layers', [1, 2, 3])
@pytest.mark.parametrize('quant_cls', [QuantRNN, QuantLSTM])
def test_returned_state_resumes_sequence(quant_cls, num_layers, return_quant_tensor):
    layer = quant_cls(5, 7, num_layers=num_layers, return_quant_tensor=return_quant_tensor)
    inp = torch.randn(8, 3, 5)
    layer.train()
    layer(inp)
    layer.eval()
    expected_out, _ = layer(inp)
    first_out, state = layer(inp[:4])
    second_out, _ = layer(inp[4:], state)
    out = torch.cat([_unpack_quant_tensor(first_out), _unpack_quant_tensor(second_out)], dim=0)
    assert torch.allclose(out, _unpack_quant_tensor(expected_out), atol=1e-5)


@pytest.mark.parametrize('return_quant_tensor', [True, False])
@pytest.mark.parametrize('shared_cell_state_quant', [True, False])
@pytest.mark.parametrize('bidirectional', [True, False])
@pytest.mark.parametrize('num_layers', [1, 2])
def test_lstm_accepts_list_of_cell_states(
        num_layers, bidirectional, shared_cell_state_quant, return_quant_tensor):
    layer = QuantLSTM(
        5,
        7,
        num_layers=num_layers,
        bidirectional=bidirectional,
        cat_output_cell_states=False,
        shared_cell_state_quant=shared_cell_state_quant,
        return_quant_tensor=return_quant_tensor)
    inp = torch.randn(4, 3, 5)
    layer.train()
    layer(inp)
    layer.eval()
    _, (hx, cx) = layer(inp)
    assert isinstance(cx, list)
    out, _ = layer(inp, (hx, cx))
    expected_out, _ = layer(inp, hx, torch.cat([_unpack_quant_tensor(c) for c in cx], dim=0))
    assert out.shape == (4, 3, 14 if bidirectional else 7)
    assert torch.allclose(_unpack_quant_tensor(out), _unpack_quant_tensor(expected_out), atol=1e-5)


def test_lstm_state_passed_twice():
    layer = QuantLSTM(5, 7)
    state = torch.zeros(1, 3, 7)
    with pytest.raises(RuntimeError):
        layer(torch.randn(4, 3, 5), (state, state), state)
