Below is an internal incident report. Write an executive summary of it for the leadership team.

Rules:
- Exactly 5 bullet points, each starting with "- ".
- Under 120 words in total.
- Cover: what happened, root cause, customer impact (with numbers), how it was fixed, and the main follow-up.
- No headings, no preamble, no closing remarks.

---

INCIDENT REPORT INC-2291: Checkout failures in us-east

Timeline (all times UTC, Dec 9)
14:02 Deploy 2026.12.09-3 of payments-api rolls out to us-east. The release raises the per-pod database
      connection pool from 20 to 80 to absorb holiday traffic.
14:06 Error rate on POST /checkout rises from 0.1% to 18%. PagerDuty pages the on-call engineer (Priya N.).
14:11 On-call confirms the errors are "too many connections" from the primary Postgres cluster pg-east-1,
      which has a hard limit of 1,500 connections. 24 payments-api pods x 80 = 1,920 possible connections.
14:19 First mitigation attempt: scale payments-api down from 24 to 18 pods. Errors drop to 9% but do not
      clear, because autoscaling adds pods back within minutes.
14:31 Incident commander (Marcus L.) declares SEV-1 and freezes all deploys.
14:38 Decision to roll back to release 2026.12.08-1.
14:49 Rollback complete. Error rate returns to 0.1% by 14:49.

Impact
- 47 minutes of degraded checkout (14:02 to 14:49).
- About 2,300 customers saw a failed checkout; 1,140 of them retried successfully within the hour.
- Estimated lost revenue: $86,000. No data was lost or corrupted. Card holds from failed attempts were
  released automatically within 24 hours.

Root cause
The connection pool size was changed without accounting for the database's connection limit at full
autoscaled pod count. The load test ran at 10 pods, where 800 connections fit comfortably, so the problem
never appeared before production.

What went well
Alerting fired within 4 minutes. The rollback path worked on the first try.

What went poorly
Scaling down was tried first and cost about 19 minutes, while autoscaling undid it. The runbook did not list
rollback as the first step for a deploy-correlated incident.

Follow-ups
1. (Owner: Platform, due Dec 20) Put PgBouncer in front of pg-east-1 so pods share a bounded pool. Main fix.
2. (Owner: Payments) Add a CI check that pool_size x max_pods stays below 80% of the database limit.
3. (Owner: SRE) Update the runbook: roll back first when an incident starts within 15 minutes of a deploy.
4. (Owner: QA) Run load tests at the maximum autoscaled pod count.
