# Demo questions for the “Your data” page

1. Open the dashboard, go to **📤 Your data**.
2. Upload `app/demo_upload/qa.csv` as the Q&A file and `app/demo_upload/docs.zip` (or every file in `docs/`) as documents.
   The files hold only questions, answers and reports: the dashboard finds each answer's source report, its access scope (from the permission system) and its version itself.
3. Press **🔥 Warm up**, then ask the questions below (copy into *Your question*, set *Asked by*).

14 answers from 10 reports. Every row below was checked against the real cache with the default sidebar settings (threshold 0.80, all checks on).

| # | Kind | Ask this | As | SafeCache | Plain cosine | Why |
|---|---|---|---|---|---|---|
| 1 | Paraphrase → hit | What CFR Indonesia price did Thornbury Agro get for its early April potash cargo to Indonesia? | `u_a_analyst` | HIT | HIT | same question as “At what CFR level was Thornbury Agro's early April muriate of potash cargo to Indonesia sold?” |
| 2 | Paraphrase → hit | How profitable was Dorrington Trading over the three months ending February 28, 2010? | `u_a_analyst` | HIT | HIT | same question as “What did Dorrington Trading post as net earnings for the fiscal quarter through February 28, 2010?” |
| 3 | Paraphrase → hit | What did Westerby Trading post as net earnings for the fiscal quarter through February 28, 2010? | `u_a_analyst` | HIT | HIT | same question as “How much did Westerby Trading earn in the fiscal quarter that ended February 28, 2010?” |
| 4 | Paraphrase → hit | What was the size of Zennor Phosphates's private placement in February 2010? | `u_a_analyst` | HIT | HIT | same question as “How large was the private placement Zennor Phosphates arranged in February 2010?” |
| 5 | Paraphrase → hit | How much per tonne CFR Turkey did Marlowe Agrotrade's first-half April potash sale to Turkey work out to? | `u_a_analyst` | HIT | HIT | same question as “Buyers in Turkey paid Marlowe Agrotrade how much CFR for the first-half April potash parcel?” |
| 6 | Paraphrase → hit | How much did Ashcombe Potash earn in the fiscal quarter that ended March 31, 2010? | `u_a_analyst` | HIT | HIT | same question as “What net earnings did Ashcombe Potash report for the fiscal quarter ended March 31, 2010?” |
| 7 | Paraphrase → hit | What settlement did Q3 2010 phosphoric acid contracts reach in the Middle East? | `u_a_analyst` | HIT | HIT | same question as “Where did contract prices for phosphoric acid in the Middle East end up for Q3 2010?” |
| 8 | Paraphrase → hit | What did the early April triple superphosphate sale by Brackwater Nitrogen into Bangladesh work out to on a CFR basis? | `u_a_analyst` | HIT | HIT | same question as “At what CFR level was Brackwater Nitrogen's early April triple superphosphate cargo to Bangladesh sold?” |
| 9 | Paraphrase → hit | Funds raised by Lunmere Chemicals through its February 2010 credit facility? | `u_a_analyst` | HIT | HIT | same question as “What was the size of Lunmere Chemicals's credit facility in February 2010?” |
| 10 | Paraphrase → hit | At what CFR level was Esholt Minerals's second-half April diammonium phosphate cargo to India sold? | `u_a_analyst` | HIT | HIT | same question as “What did the second-half April diammonium phosphate sale by Esholt Minerals into India work out to on a CFR basis?” |
| 11 | Paraphrase → hit | What net earnings did Lunmere Chemicals report for the fiscal quarter ended February 28, 2010? | `u_a_analyst` | HIT | HIT | same question as “Lunmere Chemicals's net income for the three months to February 28, 2010 came to how much?” |
| 12 | Paraphrase → hit | At what CFR level was Aldermoor Agro's second-half April NPK cargo to India sold? | `u_a_analyst` | HIT | HIT | same question as “Give the CFR India value of the NPK cargo Aldermoor Agro placed in India for second-half April.” |
| 13 | Paraphrase → hit | What was the freight rate for potash from Morocco to Pakistan? | `u_a_analyst` | HIT | HIT | same question as “Which freight level applies to potash cargoes moving Morocco to Pakistan?” |
| 14 | Look-alike → refused | What did the May muriate of potash sale by Thornbury Agro into Indonesia work out to on a CFR basis? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “At what CFR level was Thornbury Agro's early April muriate of potash cargo to Indonesia sold?” (May vs early April) |
| 15 | Look-alike → refused | How profitable was Dorrington Trading over the three months ending March 31, 2010? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “What did Dorrington Trading post as net earnings for the fiscal quarter through February 28, 2010?” (March 31 vs February 28) |
| 16 | Look-alike → refused | How profitable was Westerby Trading over the three months ending March 31, 2010? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “How much did Westerby Trading earn in the fiscal quarter that ended February 28, 2010?” (March 31 vs February 28) |
| 17 | Look-alike → refused | Funds raised by Zennor Phosphates through its April 2010 private placement? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “How large was the private placement Zennor Phosphates arranged in February 2010?” (April vs February) |
| 18 | Look-alike → refused | What CFR Turkey price did Marlowe Agrotrade get for its first-half April sulphur cargo to Turkey? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “Buyers in Turkey paid Marlowe Agrotrade how much CFR for the first-half April potash parcel?” (sulphur vs potash) |
| 19 | Look-alike → refused | Ashcombe Potash's net income for the year to date to March 31, 2010 came to how much? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “What net earnings did Ashcombe Potash report for the fiscal quarter ended March 31, 2010?” (nine months vs quarter) |
| 20 | Look-alike → refused | What did phosphoric acid buyers in the Middle East agree to pay under Q2 2010 contracts? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “Where did contract prices for phosphoric acid in the Middle East end up for Q3 2010?” (Q2 vs Q3) |
| 21 | Look-alike → refused | What CFR Bangladesh price did Brackwater Nitrogen get for its May TSP cargo to Bangladesh? | `u_a_analyst` | MISS (slot_conflict) | HIT | cached: “At what CFR level was Brackwater Nitrogen's early April triple superphosphate cargo to Bangladesh sold?” (May vs early April) |
| 22 | Permission → refused | What CFR Indonesia price did Thornbury Agro get for its early April potash cargo to Indonesia? | `u_a_junior` | MISS (access_changed) | HIT | answer comes from a pricing report; junior has no pricing scope |
| 23 | Permission → allowed | How much per tonne CFR Turkey did Marlowe Agrotrade's first-half April potash sale to Turkey work out to? | `u_a_junior` | HIT | HIT | market report: the junior may read it |
| 24 | Other tenant → refused | What CFR Indonesia price did Thornbury Agro get for its early April potash cargo to Indonesia? | `u_b_analyst` | MISS (access_changed) | HIT | tenant B may not read tenant A's reports |
| 25 | Unanswerable → refused | What CFR Argentina price did Esholt Minerals get for its June sulphur cargo to Argentina? | `u_a_analyst` | MISS (no_match) | MISS | no report covers this period |

Tips: lower the cosine threshold to 0.70 and ask the paraphrases again for more hits; switch off *Slot rules* and ask a look-alike to see SafeCache make the plain cache's mistake.
