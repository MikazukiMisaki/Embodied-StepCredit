# Independent Leduc policy submission

Give each author this brief and the exported legal-action template only. Each author should work independently of other authors and of the group fitting the opponent models. Use a distinct anonymous author identifier and retain the dated authorship and independence declaration with the study custodian.

Construct a two-player OpenSpiel `leduc_poker` policy with `suit_isomorphism=True`. Supply one probability vector per information-state string, covering both seats. The template lists all legal actions in ascending integer order. Replace the action lists with probabilities in that order. Output a UTF-8 JSON object with exactly those keys and no duplicate keys. Each vector must contain finite nonnegative numbers summing to one within `1e-12`. A deterministic vector is allowed. The evaluation code applies its own smoothing. Use only the information in the key and the public game rules.

Include a short independently written description, a license allowing redistribution, a UTC timestamp and a SHA-256 commitment to the exact file bytes. Retain the original bytes until the study custodian verifies the commitment. Do not exchange policies, request intermediate scores or revise the policy based on evaluation. Submit the data file alone for evaluation. Keep contributor metadata separately for blinded review.
