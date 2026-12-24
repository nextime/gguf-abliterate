# Licensing notes

## The tool

This repository (code, docs, tests): MITNC-1.0, see `LICENSE`.

## The abliterated Mistral 5 Nano weights

The base model is under the **Mistral 5 Ecosystem Open-Weight License** (LICENSE.md in
mistralai/NemoChonk-Nano-95B-A7B-Preview; the ggml-org GGUF repo carries the same file,
byte-identical, checked 2026-12-24). It is "a modified version of the MIT license". What matters:

- **Derivatives are allowed and may be published.** Grant: "to (a) use, copy, modify, merge,
  publish, distribute, sublicense, and/or sell copies of the Model; (b) run, deploy, further train
  or otherwise modify the Model and create derivative works from it; and (c) permit persons to
  whom the Model is furnished to do so".
- **Notice must travel with it.** Condition 1: "The above copyright notice and this permission
  notice shall be included in all copies or substantial portions of the Model." (Attribution
  notice: "2026 - Mistral".) So the HF repo must ship Mistral's LICENSE.md.
- **Commercial-licence trigger.** Condition 2: anyone who "operates a Model as a Service business"
  or has over USD 1 billion revenue "must enter into a separate commercial license with Mistral
  before using the Model or its derivative works for any purpose". "Model as a Service" = giving a
  third party access for inference or post-training (API, hosted endpoint) with meaningful
  control over inputs, parameters or training data; not end-user products with the capability
  embedded in specific features, not relaying to models hosted by others. Condition 3 exempts
  temporary internal testing/evaluation. This binds every downstream user of our weights too, and
  it matters for any deployment that offers the model through an API to third parties.
- **No naming restriction and no acceptable-use policy** in the licence text. Using "Mistral" in
  the repo name is not forbidden by it (trademark law aside); a neutral name with "based on
  mistralai/NemoChonk-Nano-95B-A7B-Preview" in the card is the safe choice.
- **Adding MITNC to the weights.** The grant includes "sublicense", so extra terms on our copy are
  possible, but Mistral's notice and conditions 1-3 still apply to everyone, and a sublicense
  cannot grant more than we received. The safe form: weights distributed under Mistral's licence
  (its LICENSE.md included), with our MITNC applying to our tool and to what we add (card text,
  scripts). Putting MITNC on the weights as an additional restriction is a decision for the
  owner; it does not remove Mistral's terms.
