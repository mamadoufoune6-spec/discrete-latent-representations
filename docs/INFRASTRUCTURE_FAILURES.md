# Infrastructure failures and fixes

- Initial report/audit dry run raised `KeyError: config`: the discovery loop
  included `historical_baselines/`, whose aggregate summary schema differs from
  a new single-arm summary. Corrected discovery to treat historical results
  separately; the scheduling/evaluation discovery uses the same exclusion.
  No model output, architecture, optimizer setting or experimental result changed.
  Primary training continued unaffected. Report/audit checks were rerun.
