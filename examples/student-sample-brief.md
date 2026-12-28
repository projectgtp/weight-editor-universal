# Weight Master Brief — backup-base-v943-step3000.ccai2

- Format: **ccai** (auto-discovered) · params **3,056,576** · tensors 57 · bytes 12,226,336
- Layers inferred: 6 [0, 1, 2, 3, 4, 5] · dtypes {'F32': 57}
- sha256 `f330ff3c190756f4…` · original unchanged: True

- Metadata: `{'d_model': 192, 'n_layer': 6, 'n_head': 6, 'ctx': 4096, 'vocab': 2048, 'mlp': 512, 'arch': 'RoPE+RMSNorm+SwiGLU+tied-emb'}`

## Structure (group param hisab)

| Group | Params | Tensors |
|---|---|---|
| head | 2,240 | 2 |
| layer0.attn | 147,456 | 2 |
| layer0.mlp | 294,912 | 3 |
| layer0.norm | 384 | 2 |
| layer0.other | 768 | 2 |
| layer1.attn | 147,456 | 2 |
| layer1.mlp | 294,912 | 3 |
| layer1.norm | 384 | 2 |
| layer1.other | 768 | 2 |
| layer2.attn | 147,456 | 2 |
| layer2.mlp | 294,912 | 3 |
| layer2.norm | 384 | 2 |
| layer2.other | 768 | 2 |
| layer3.attn | 147,456 | 2 |
| layer3.mlp | 294,912 | 3 |
| layer3.norm | 384 | 2 |
| layer3.other | 768 | 2 |
| layer4.attn | 147,456 | 2 |
| layer4.mlp | 294,912 | 3 |
| layer4.norm | 384 | 2 |
| layer4.other | 768 | 2 |
| layer5.attn | 147,456 | 2 |
| layer5.mlp | 294,912 | 3 |
| layer5.norm | 384 | 2 |
| layer5.other | 768 | 2 |
| tokEmb | 393,216 | 1 |

## Meaning decode summary

- Decoded 57/57 tensor, params 3,056,576/3,056,576
> Weight distributed number; ekta weight e word/fact thake na. Meaning = role + activation + behaviour. Ei report passive pattern dey, semantic label dey na. Hint gulo probe/ablation diye verify na kore edit kora jabe na.

| Layer | Params | Std | Norm | Near-zero% | Outlier% |
|---|---|---|---|---|---|
| layer0 | 443,520 | 0.067526 | 44.971 | 0.16 | 0.170 |
| layer1 | 443,520 | 0.064719 | 43.102 | 0.16 | 0.179 |
| layer2 | 443,520 | 0.064052 | 42.658 | 0.16 | 0.098 |
| layer3 | 443,520 | 0.066217 | 44.099 | 0.16 | 0.113 |
| layer4 | 443,520 | 0.069596 | 46.349 | 0.14 | 0.107 |
| layer5 | 443,520 | 0.049714 | 33.11 | 0.18 | 0.023 |

### Editor hints (evidence shoho)

- **[low-effective-rank]** `tokEmb` — effective rank 48.629 / 192 (ratio 0.2533), top1 energy 0.3361. Probe: top singular direction ablate kore probe NLL dekho; kom direction ei kaj chole kina
- **[low-effective-rank]** `layers.5.projw` — effective rank 27.852 / 192 (ratio 0.1451), top1 energy 0.2546. Probe: top singular direction ablate kore probe NLL dekho; kom direction ei kaj chole kina
- **[layer-scale-imbalance]** `layer5` — layer norm 33.11 vs median 43.600 (ratio 0.759). Probe: oi layer ablate/scale kore probe; sesh layer choto howa normal o hote pare, behaviour diye jachai

## Explain sample value

- `layers.0.qkvw` = **-0.041**: negative (pull/ulta), percentile 21.972, |w| boro ache 43.9417%, robust-z -0.79 -> normal: tensor er sadharon number der moddhe. input feature theke Q/K/V channel e push/pull. Positive: input barle oi Q/K/V channel bare; negative: input barle channel kome (ultay). QK dot product e sign mile attention score bare/kome, V te sign value er direction thik kore.
- `layers.0.qkvw` = **0.56**: positive (push), percentile 99.999, |w| boro ache 0.0009%, robust-z 10.775 -> extreme outlier: ei tensor e emon number pray nai bollei chole (range er onek baire). input feature theke Q/K/V channel e push/pull. Positive: input barle oi Q/K/V channel bare; negative: input barle channel kome (ultay). QK dot product e sign mile attention score bare/kome, V te sign value er direction thik kore.

## Edit capability table

| Status | Tensors | Params |
|---|---|---|
| exact | 57 | 3,056,576 |
| lossy | 0 | 0 |
| refuse | 0 | 0 |

| Dtype | Status | Tensors | Params |
|---|---|---|---|
| F32 | exact | 57 | 3,056,576 |

## Runtime activation / logit lens

- Adapter ccai-chromamind (weight_activation.py) · d192 L6 H6 mlp512 ctx4096 · parity diff 1.11e-05 · probe position 719

| Layer | resid norm in->out | attn/resid | mlp/resid | cos in-out | gate off% | dead ch |
|---|---|---|---|---|---|---|
| 0 | 1.294428->5.389481 | 1.49699 | 1.917644 | 0.335834 | 0.00 | 0 |
| 1 | 5.389481->8.127751 | 0.686594 | 0.524795 | 0.709523 | 0.00 | 0 |
| 2 | 8.127751->9.305103 | 0.287386 | 0.454923 | 0.859083 | 0.00 | 0 |
| 3 | 9.305103->11.416726 | 0.30073 | 0.503147 | 0.843052 | 0.00 | 0 |
| 4 | 11.416726->14.74577 | 0.27246 | 0.789137 | 0.740213 | 0.00 | 0 |
| 5 | 14.74577->17.153599 | 0.179267 | 0.394648 | 0.914059 | 0.00 | 0 |

Logit lens (greedy token kon stage e rank 1):
- `chat:hi` -> 'H' (p=0.9947): embed:r443 -> layer0:r54 -> layer1:r2 -> layer2:r1 -> layer3:r1 -> layer4:r1 -> layer5:r1
- `code:red circle on blue canvas` -> 'canvas' (p=0.9998): embed:r23 -> layer0:r1 -> layer1:r4 -> layer2:r1 -> layer3:r1 -> layer4:r1 -> layer5:r1
- `chat:97+86?` -> '97' (p=0.9872): embed:r242 -> layer0:r83 -> layer1:r4 -> layer2:r4 -> layer3:r1 -> layer4:r1 -> layer5:r1
- Top prev-token head: {'layer': 0, 'head': 1, 'probes': 15, 'entropy_mean': 1.358052, 'max_weight_mean': 0.540946, 'to_first_mean': 0.044005, 'to_prev_mean': 0.488895, 'to_self_mean': 0.135054}
- Top first-token head: {'layer': 1, 'head': 1, 'probes': 15, 'entropy_mean': 1.499764, 'max_weight_mean': 0.531038, 'to_first_mean': 0.396202, 'to_prev_mean': 0.05839, 'to_self_mean': 0.057054}
- patching/generation full report er jonno weight_activation.py alada chalao; master summary te activation+lens matro

## Editor AI brief

### Ki jana
- format ccai auto-discovered, params 3,056,576
- layer 6 ta (name theke infer: [0, 1, 2, 3, 4, 5])
- edit: exact 57 tensor / 3,056,576 param, lossy 0 / 0, refuse 0 / 0
- meaning decode 57/57 tensor, 3 hint evidence shoho
- runtime activation+logit lens ache, parity diff 1.11e-05

### Ki ajana
- neuron/channel er word/fact label passive+summary theke ajana; patching/ablation/SAE causal proof lagbe

### Edit candidate kothay
- [low-effective-rank] tokEmb: effective rank 48.629 / 192 (ratio 0.2533), top1 energy 0.3361 -> probe: top singular direction ablate kore probe NLL dekho; kom direction ei kaj chole kina
- [low-effective-rank] layers.5.projw: effective rank 27.852 / 192 (ratio 0.1451), top1 energy 0.2546 -> probe: top singular direction ablate kore probe NLL dekho; kom direction ei kaj chole kina
- [layer-scale-imbalance] layer5: layer norm 33.11 vs median 43.600 (ratio 0.759) -> probe: oi layer ablate/scale kore probe; sesh layer choto howa normal o hote pare, behaviour diye jachai
- layer0 residual cos in-out 0.335834 -- binding probe/edit ekhan theke suru korar candidate (patching diye causal proof age)

### Risk
- passive hint ekai edit permission na: probe/ablation -> backup copy te edit -> frozen exam, original safe
- single weight e word/fact thake na; meaning = role + activation + behaviour

Next order: hint -> runtime probe/ablation -> backup copy te edit recipe (weight_editor.py edit) -> frozen exam. Original kokhono edit na.
