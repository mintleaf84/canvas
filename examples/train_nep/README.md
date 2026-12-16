# CPU NEP4 training in two generations

Install CANVAS with the NEP extra from the source root using
`python -m pip install ".[nep]"`. Use a fresh copy of this folder.
The two periodic Si frames have synthetic labels for checking execution.
They are unsuitable for fitting a physical Si model.

```sh
canvas --run task.in --result-file result.json
```

The same job is in [task.json](task.json). Use either deck. The second
generation should give validation loss near 3.1093 on CPU. Inspect
`out/canvas_train_summary.txt`, `out/canvas_train_loss.pdf` and the individual
energy, force and stress parity PDFs. The text model is `out/canvas_best.nep`.
For continuation keep `out/canvas_restart.pt`, set `resume_calc = True` in
the train section and increase `generations` to 4. A missing input model
raises an error. Omit the model path for scratch training.

See the [training guide](../../src/train/README.md) for the equations,
AdamW settings, input units and limitations.
