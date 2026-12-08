# Model input contract

The exact tensors the translation model receives, and what is checked about them
before any training run.

Verified by `fidelqubee.tokenization.conditioning` against Transformers 5.26.0.
Evidence: `artifacts/round04/model-compatibility.json`. The decision behind it:
`docs/decisions/ADR-006-model-language-conditioning.md`.

## The contract

For `amh_Ethi → gaz_Latn`, one example of a padded batch:

```
input_ids      : [256009, 10234, 7781, ..., 2,      1,  1,  1]
                   amh_Ethi  <source pieces>   </s>  <pad>
attention_mask : [1,      1,     1,    ..., 1,      0,  0,  0]
labels         : [256135, 8812,  443,  ..., 2,   -100, -100, -100]
                   gaz_Latn  <target pieces>  </s>  ignored
```

| element | value | why |
|---|---|---|
| source language token | first position of `input_ids` | this is the current NLLB arrangement, verified rather than assumed |
| EOS | id 2, after the last content piece | before padding, never after |
| padding | id 1 | `tokenizer.pad_token_id` |
| attention mask | 1 on content and EOS, 0 on padding | must match the padding exactly |
| target language token | first position of `labels` | the model learns to emit it, which is how generation is forced |
| label padding | `-100` | `CrossEntropyLoss(ignore_index=-100)` skips it |
| decoder start | `config.decoder_start_token_id` | read from the config, not hardcoded |

**Label padding is `-100`, never the pad token.** Padding labels with id 1 would
train the model to emit padding, and the loss would fall while the model got
worse at the thing being asked of it. `no_label_padded_with_pad_token` is a
separate assertion from `labels_pad_with_ignore_index` because the two failures
look identical in a loss curve and different in the tensor.

## Verified, both directions

`conditioning.check_batch` asserts twelve properties. Measured on 16 authorized
development pairs per direction:

| property | amh→gaz | gaz→amh |
|---|---|---|
| every sequence starts with the source language token | yes | yes |
| every label starts with the target language token | yes | yes |
| every sequence ends with EOS before padding | yes | yes |
| attention mask matches padding exactly | yes | yes |
| label padding is `-100` | yes | yes |
| no label padded with the pad token | yes | yes |
| truncated sequences | 0 | 0 |
| contract holds | **yes** | **yes** |

The arrangement was read off a real encode rather than taken from
documentation, because the position of the language token changed between
fairseq, Transformers 4.x `legacy_behaviour` and current Transformers, and a
project that guesses wrong trains a model that works and is conditioned on
nothing. `Arrangement` records `language_token_leads`, `language_token_trails`
and the EOS index for both the current and the legacy setting.

## Mutable language state

`NllbTokenizer` stores `src_lang` and `tgt_lang` as mutable attributes. A
tokenizer instance reused across directions can therefore leak state between
batches, producing a model that translates one direction well for a reason no
loss curve explains.

Measured on one shared instance: **24 alternating direction switches, 384
sequences, 0 mismatches, leak-free.** Retained as a test rather than treated as
settled, because it is a property of this version and not of the design.

**Mixed-direction batches are built by encoding each direction separately and
concatenating.** Setting `src_lang` once cannot be correct for a batch with two
source languages. The alternative — sorting the dataset by direction — would
correlate direction with training step, so the model would see one direction
early and the other late. Separate encoding costs one extra tokenizer call per
batch, which against a 13.7-second construction and a 0.286 ms-per-sentence
encode is not a cost worth optimizing.

## Truncation

`max_length` is 128 content tokens. On the authorized development set that
truncates nothing: the 99th percentile is 101 tokens for Amharic and 104 for
Afaan Oromoo under NLLB-200, with a maximum of 167 on one Amharic sentence.
`truncated_sequences` is reported with every batch check so a corpus change that
starts truncating is visible rather than silent.

## Save and reload

A tokenizer saved and loaded back must behave identically, or a Colab notebook
that reloads from a checkpoint is training a different tokenizer from the one
that produced the cached data. Measured: length 256,204 before and after, every
language id preserved, encoding byte-identical.

## What is not in the contract yet

- **Forced target-language generation at inference.** The target language token
  leads the labels, which is the mechanism, but no generation call is exercised
  in Round 04 because there is no trained model to generate with.
- **Gradient accumulation and dynamic padding interactions.** The contract is
  checked on statically padded batches. A collator that pads per batch has to
  preserve every property above, and the check will be run against the real
  collator in Round 05.
