# Forge Hub account security

## Local preview

Run the frontend on http://localhost:3000/workspace with the matching backend-hardening API. The issuer requires the exact localhost host and origin. Use the same absolute FORGE_PASSKEY_DIR in both processes. The backend defaults to ~/.forge-hub/local-preview. Restrict that directory to the operator. Keep the RSA signing key (issuer.pem, at least 2048 bits), older credential files and accounts.sqlite outside the repository. Provide only the matching public PEM to FastAPI via AUTH_PUBLIC_KEY. Use AUTH_ISSUER=fh-f2-preview and AUTH_AUDIENCE=fh-local.

The Node 26 server uses the built-in SQLite driver for the local issuer. FastAPI opens the login registry read-only. PostgreSQL continues to hold documents, history and the shared authenticated request budget. Each preview API request checks the JWT signature, identity, issuer, audience, expiry and active session. A missing registry fails closed. Revocation takes effect on the next request. It cannot retract a response already sent or interrupt work already authorized.

## Who can do what

Each local installation has one membership directory. New accounts are Members, including the first signup. Everyone can use their own PDFs and conversations. An Admin can suspend and restore Members. The Owner can also promote or demote Admins and suspend or restore them. No role grants another person's chat or document access. Changing someone's access ends their sessions. Restoring access requires a new sign-in.

To initialize the first Owner, sign in with your own passkey. In a private terminal in apps/frontend run

    node --env-file=.env.local scripts/setup-owner.mjs

Open Account, enter the code and verify your passkey. The code expires in ten minutes and works once. Running the command again before redemption invalidates the previous code. Anyone with the code and a verified account could claim ownership, so do not share it. The command refuses to issue a grant after ownership is established.

## Recovery and sessions

- In Account, add a backup passkey on another authenticator. Confirm your current identity first. Use the backup like any sign-in key. To remove a lost key, sign in with a different key and verify with that key.
- Generate six single-use codes and store them offline. Only hashes persist. Replacement makes previous codes invalid. Without a usable passkey or saved code there is no self-service recovery.
- On the sign-in screen, open Lost your passkey? and use one code to register a replacement. The issuer verifies the new key before committing recovery. Success disables all earlier keys, consumes the entire code set and revokes prior sessions. Generate fresh codes immediately. A failed database transaction rolls back all changes.
- Account lists current logins. Revoke one, sign out here, or sign out everywhere. Access tokens last one hour. Reset deletes the active document workspace. Sign out preserves workspace data subject to its independent inactivity timeout. Recovery restores account identity. Workspace pointers are tab-specific.
- An older JSON credential is imported on its first successful sign-in, preserving its original subject. Disabled keys remain recorded so old files cannot reactivate them. Existing pre-upgrade tokens require sign-in again.

## Limits and operating boundaries

The preview has one loopback origin. Across workers it permits 60 ordinary authentication requests per fixed minute, including up to 12 login starts, five registration starts and five recovery starts. Sign-out and revocation have a separate budget of 60. Challenges expire in three minutes and are consumed once. The API defaults to 120 authenticated requests per user per minute. These are separate controls.

Back up the registry consistently with SQLite backup tools. Never roll back to a JSON-only issuer after recovery, or restore stale keys, roles or tokens as active. Stop sign-ins during incident recovery. Reconcile disabled keys and suspensions, clear challenges, outstanding grants, recovery codes and sessions, and rotate compromised signing material before reopening.

## Public deployment requirements

The local issuer is intentionally rejected by the production API. Do not expose it through a proxy. Before public launch, provision a trusted HTTPS domain and WebAuthn relying party, a production identity provider with protected signing keys and verifiable revocation, shared durable membership and rate-limit storage, and a recovery process for lost owner access. Enforce limits per trusted client address and account at ingress. Strip untrusted forwarding headers. Separate organizations and authorize memberships explicitly if adding teams. Verify cross-tenant isolation, revocation during streams, recovery notifications, audit trails, retention, restore procedures and multi-worker load before launch. The external bearer-token path relies on its own issuer and does not consult this preview registry.
