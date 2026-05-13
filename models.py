import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_model(embedding_dim, n_positions,num_heads, num_layers,args):
    if args.large_scale_ICL:
        model = TransformerModel_LS(
            n_positions=2 *n_positions,
            n_embd=embedding_dim,
            n_layer=num_layers,
            n_head=num_heads,
            args=args
        )
    else:
        model = TransformerModel(
            n_positions=2 * n_positions,
            n_embd=embedding_dim,
            n_layer=num_layers,
            n_head=num_heads,
            args=args
        )
    return model


class TransformerModel_LS(nn.Module):
    def __init__(self, n_positions, n_embd, n_layer, n_head,args):
        super(TransformerModel_LS, self).__init__()
        configuration = GPT2Config(
            n_positions=2 * n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
        )
        self.name = f"gpt2_embd={n_embd}_layer={n_layer}_head={n_head}"
        self.n_positions = n_positions
        self._read_in = nn.Linear(args.numofAnt*args.numofAP*2+int(args.modulationAware)+int(args.numberUEAware), n_embd)
        self._backbone = GPT2Model(configuration)
        self._read_out = nn.Linear(n_embd, 2)

    @staticmethod
    def _combine(xs_b, ys_b):
        """Interleaves the x's and the y's into a single sequence."""
        bsize, points, dim = xs_b.shape
        bsize_y, points_y, dim_y = ys_b.shape
        '''zero pad to match dimension'''
        ys_b=torch.cat((ys_b,torch.zeros(bsize_y,points_y,dim-dim_y).to(device)),dim=2)
        zs = torch.stack((xs_b, ys_b), dim=2)
        zs = zs.view(bsize, 2 * points, dim)
        return zs

    def forward(self, ys_batch, xs_batch):
        task_token=ys_batch[:,:4,:]
        zs = self._combine(ys_batch[:,4:,:], xs_batch)
        zs = torch.cat((task_token,zs.to(torch.float32)),axis=1)
        embeds = self._read_in(zs)
        output = self._backbone(inputs_embeds=embeds).last_hidden_state
        prediction = self._read_out(output)
        '''Mapping to Constallation Symbol'''
        return prediction[:, 4::2, :]




class TransformerModel_LS_OFDM(nn.Module):
    """M7-base: HF GPT-2 backbone + 2D block-causal mask + OFDM prompt.

    Disentanglement baseline vs M7-axial. SAME prompt structure (same task
    tokens, same sparse-comb pattern, same y-first interleaving — produced by
    train.OFDM_axial_token_processing), only the backbone differs:

      M7-axial: 4D axial transformer (time-causal + freq-DSConv + freq-bidir)
      M7-base:  flat 1D GPT-2 backbone + custom 2D block-causal mask

    Block-causal mask semantics (matching plan §D3-bis):
      - within an SC's 2(T_p+1)=18 tokens: causal (per-SC ICL)
      - across SCs                       : bidir (freq aggregation)
      - 4 task tokens (prefix)           : full bidir to/from everything

    Implementation: HF GPT2Attention uses `self.bias[..., key_len-query_len:key_len,
    :key_len]` as the causal mask. We override every layer's bias buffer with our
    block-causal mask of shape (1, 1, L_total, L_total). config.n_positions is
    set to L_total exactly so the slice gives the full mask.

    Forward signature mirrors TransformerModel_OFDM_Axial:
        forward(ys_batch, xs_batch) -> pred[B, N_sc, T_p+1, 2]
    """

    def __init__(self, n_sc, t_p_plus_1, n_embd, n_layer, n_head, args, *,
                 n_task=4):
        super().__init__()
        self.n_sc = int(n_sc)
        self.t_p_plus_1 = int(t_p_plus_1)
        self.t_tok = 2 * self.t_p_plus_1
        self.n_task = int(n_task)
        self.n_embd = int(n_embd)

        L_total = self.n_task + self.n_sc * self.t_tok
        self.L_total = L_total

        configuration = GPT2Config(
            n_positions=L_total,
            # vocab_size=2 because we feed `inputs_embeds` directly (the WTE matrix
            # is never accessed). Default 50257×n_embd would dominate param count
            # for no reason on our tiny d≤128 budget. Must be ≥ 2 for HF to init.
            vocab_size=2,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
        )
        d_in = (args.numofAnt * args.numofAP * 2
                + int(args.modulationAware) + int(args.numberUEAware)
                + (4 if getattr(args, 'bit_aware', False) else 0))
        self._read_in = nn.Linear(d_in, n_embd)
        self._backbone = GPT2Model(configuration)
        self._read_out = nn.Linear(n_embd, 2)
        self.name = (f"gpt2_block_causal_d{n_embd}_l{n_layer}_h{n_head}"
                     f"_nsc{n_sc}")

        # Build block-causal mask and overwrite every layer's bias buffer.
        # HF convention: True = allowed (not masked). Stored as (1, 1, L, L).
        block_mask = self._build_block_causal_mask()
        for layer in self._backbone.h:
            # PyTorch updates buffer in-place when its attribute name matches an
            # existing buffer registered via register_buffer().
            layer.attn.bias = block_mask

    def _build_block_causal_mask(self):
        """Return (1, 1, L_total, L_total) bool mask. True = allowed."""
        L = self.L_total
        n_task = self.n_task
        n_sc = self.n_sc
        t_tok = self.t_tok
        mask = torch.ones(L, L, dtype=torch.bool)
        # Block "future" tokens within each per-SC block (causal lower-tri).
        future_tri = torch.triu(torch.ones(t_tok, t_tok, dtype=torch.bool),
                                diagonal=1)
        for s in range(n_sc):
            start = n_task + s * t_tok
            end = start + t_tok
            # block the upper-tri ("future") slots in this SC
            mask[start:end, start:end] = mask[start:end, start:end] & ~future_tri
        return mask.view(1, 1, L, L)

    def forward(self, ys_batch, xs_batch):
        """
        ys_batch: (B, n_task + N_sc*(T_p+1), D_y)
        xs_batch: (B, N_sc, T_p+1, 2)
        returns:  (B, N_sc, T_p+1, 2)  — pred at y positions per SC
        """
        B = ys_batch.shape[0]
        task_token = ys_batch[:, :self.n_task, :]                       # (B, n_task, D_y)
        y_seq = ys_batch[:, self.n_task:, :]                            # (B, N_sc*(T+1), D_y)
        D_y = y_seq.shape[-1]
        y_grid = y_seq.reshape(B, self.n_sc, self.t_p_plus_1, D_y)      # (B, N_sc, T+1, D_y)

        # Interleave y-then-x along T axis (same convention as axial / original).
        D_x = xs_batch.shape[-1]
        assert D_y >= D_x, (
            f"D_y={D_y} should be >= D_x={D_x} for zero-padding x to y's dim"
        )
        xs_padded = F.pad(xs_batch.to(ys_batch.dtype), (0, D_y - D_x))   # (B, N_sc, T+1, D_y)
        zs = torch.stack((y_grid, xs_padded), dim=3)                    # (B, N_sc, T+1, 2, D_y)
        zs = zs.reshape(B, self.n_sc * self.t_tok, D_y)                 # FLAT (B, N_sc*t_tok, D_y)

        # Prepend task tokens to form full 1D sequence.
        seq = torch.cat((task_token, zs), dim=1)                        # (B, L_total, D_y)
        embeds = self._read_in(seq.to(torch.float32))                   # (B, L_total, n_embd)

        # Backbone forward with our custom block-causal mask (set via bias buffer).
        out = self._backbone(inputs_embeds=embeds).last_hidden_state    # (B, L_total, n_embd)
        pred = self._read_out(out)                                      # (B, L_total, 2)

        # Read out at y positions per SC. y positions are n_task + s*t_tok + 0,2,...,2T_p.
        rest = pred[:, self.n_task:, :].reshape(B, self.n_sc, self.t_tok, 2)
        return rest[:, :, 0::2, :]                                      # (B, N_sc, T+1, 2)


def build_ls_ofdm_model(args):
    """Build the M7-base flat-GPT-2 + block-causal-mask model from args."""
    t_p_plus_1 = int(args.dimPilotMatrix) + int(args.numofDataSymbols)
    return TransformerModel_LS_OFDM(
        n_sc=int(args.n_sc),
        t_p_plus_1=t_p_plus_1,
        n_embd=int(getattr(args, "n_embd_axial", 96)),
        n_layer=int(getattr(args, "axial_layers", 4)),
        n_head=int(getattr(args, "axial_heads", 4)),
        args=args,
        n_task=int(args.numofUE_max),
    )


class TransformerModel(nn.Module):
    def __init__(self, n_positions, n_embd, n_layer, n_head,args):
        super(TransformerModel, self).__init__()
        configuration = GPT2Config(
            n_positions=2 * n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
        )
        self.name = f"gpt2_embd={n_embd}_layer={n_layer}_head={n_head}"
        self.n_positions = n_positions
        self._read_in = nn.Linear(args.numofAnt*args.numofAP*2+int(args.modulationAware)+int(args.numberUEAware), n_embd)
        self._backbone = GPT2Model(configuration)
        self._read_out = nn.Linear(n_embd, 2)

    @staticmethod
    def _combine(xs_b, ys_b):
        """Interleaves the x's and the y's into a single sequence."""
        bsize, points, dim = xs_b.shape
        bsize_y, points_y, dim_y = ys_b.shape
        '''zero pad to match dimension'''
        ys_b=torch.cat((ys_b,torch.zeros(bsize_y,points_y,dim-dim_y).to(device)),dim=2)
        zs = torch.stack((xs_b, ys_b), dim=2)
        zs = zs.view(bsize, 2 * points, dim)
        return zs

    def forward(self, ys_batch, xs_batch):
        zs = self._combine(ys_batch, xs_batch)
        zs = zs.to(torch.float32)
        embeds = self._read_in(zs)
        output = self._backbone(inputs_embeds=embeds).last_hidden_state
        prediction = self._read_out(output)
        '''Mapping to Constallation Symbol'''
        return prediction[:, ::2, :]
