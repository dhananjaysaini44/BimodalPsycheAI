# BiModalPsyche Backend

Spring Boot REST API for account registration, email verification, JWT authentication, and assessment-session lifecycle management.

## Current API scope

Implemented HTTP endpoints:

| Method | Path | Authentication | Purpose |
|---|---|---|---|
| `POST` | `/auth/send-otp` | Public | Send an email verification code. |
| `POST` | `/auth/verify-otp` | Public | Verify the code sent to an email. |
| `POST` | `/auth/register` | Public | Create an account after email verification and consent. |
| `POST` | `/auth/login` | Public | Authenticate and issue access and refresh tokens. |
| `POST` | `/auth/refresh` | Refresh cookie | Rotate the refresh token and issue a new access token. |
| `POST` | `/auth/logout` | Refresh cookie optional | Revoke the current refresh session and clear its cookie. |
| `POST` | `/session/start` | Access JWT | Create a session with an immutable `VOICE` or `PHQ8` pathway. |
| `GET` | `/session/draft` | Access JWT | Find the user's unfinished session. |
| `GET` | `/session` | Access JWT | List the authenticated user's sessions. |
| `GET` | `/session/{sessionId}` | Access JWT | Fetch one session owned by the authenticated user. |
| `POST` | `/session/resume/{sessionId}` | Access JWT | Resume an unfinished session. |
| `POST` | `/session/complete/{sessionId}` | Access JWT | Finalize a session; VOICE runs ASR/crisis screening first and pauses instead of completing when flagged. |
| `POST` | `/session/abandon/{sessionId}` | Access JWT | Abandon an unfinished session while retaining its record. |
| `DELETE` | `/session/{sessionId}` | Access JWT | Permanently delete one owned session and its associated records/audio. |
| `GET` | `/questions/active` | Access JWT | Fetch the active question bank and its variants. |
| `GET` | `/session/{sessionId}/question/next` | Access JWT | Get the next question selected for an owned session. |
| `POST` | `/session/{sessionId}/question/answer` | Access JWT | Record that the participant answered the current voice prompt and advance the prompt sequence. |
| `POST` | `/session/{sessionId}/turns` | Access JWT | Reject text-turn submissions; use the selected pathway's input endpoint. |
| `POST` | `/session/{sessionId}/crisis` | Access JWT | Screen optional safety text separately from scoring; pause the unfinished session and return resources when flagged. |
| `GET` | `/crisis/resources` | Access JWT | List active support resources for the persistent Crisis Support control. |
| `POST` | `/session/{sessionId}/audio` | Access JWT | Encrypt and store the single complete interview recording for a `VOICE` session. |
| `GET` | `/session/{sessionId}/audio` | Access JWT | Read metadata for the stored session recording. |
| `GET` | `/session/{sessionId}/turns` | Access JWT | Read the ordered voice prompts marked as answered. |
| `GET` | `/session/{sessionId}/phq8/answers` | Access JWT | Read eight numbered PHQ-8 answer slots for a `PHQ8` session. |
| `PUT` | `/session/{sessionId}/phq8/answers` | Access JWT | Save all eight scored answers (`0`-`3`) for a `PHQ8` session. |
| `POST` | `/session/{sessionId}/assessment` | Access JWT | Read the VOICE result generated during completion or deterministically score PHQ-8 answers. |
| `GET` | `/session/{sessionId}/assessment` | Access JWT | Read a previously generated assessment result. |
| `GET` | `/user/profile` | Access JWT | Read the authenticated user's profile; email is returned but immutable. |
| `PUT` | `/user/profile` | Access JWT | Update editable profile and demographic fields without changing email or consent/security state. |
| `POST` | `/user/security/send-otp` | Access JWT | Send a one-time email code bound to either password change or account deletion. |
| `PUT` | `/user/password` | Access JWT | Change the password after verifying the current password; revokes refresh sessions. |
| `DELETE` | `/user/account` | Access JWT | Permanently delete the account and its associated data after password confirmation. |

Every session has exactly one required pathway (`VOICE` or `PHQ8`), which cannot change when resumed. In `VOICE`, the backend serves one prompt at a time; the client records one continuous interview and uploads one PCM WAV file after all prompts are answered. The encrypted session recording is sent directly to the ML engine's `/fusion/multimodal` endpoint for ASR and audio/text fusion. PHQ-8 sessions accept eight integer answer scores and calculate their total in Spring Boot without calling the ML engine; the PHQ-8 total is never used to infer crisis status. Optional safety text is handled by a separate endpoint and is not included in either pathway's scoring. A user's unfinished-session limit, resume, abandon, and delete behavior is unchanged.

## Requirements and configuration

- Java 27 and the included Maven wrapper (`mvnw.cmd` on Windows).
- PostgreSQL database (Neon is supported), configured with `DB_URL`, `DB_USERNAME`, and `DB_PASSWORD`. `DB_URL` must be a PostgreSQL JDBC URL and use Neon TLS, for example `jdbc:postgresql://<Neon-host>/<database>?sslmode=require`.
- Docker Compose reads `NEON_DB_URL`, `NEON_DB_USERNAME`, and `NEON_DB_PASSWORD` from the root `.env` and maps them to the backend's `DB_*` variables.
- Email delivery uses the Brevo transactional email API, configured with `BREVO_API_KEY` and `MAIL_FROM` (a verified sender address). Send-OTP requires a functioning Brevo account and valid API key.
- `JWT_SECRET` must be Base64-encoded key material of at least 256 bits. Provide it through the environment; do not commit it.
- `ENCRYPTION_KEY` must be Base64-encoded 32-byte AES key material. Generate a unique key for the environment and keep it outside source control; encrypted session responses cannot be recovered if this key is lost.
- `ML_ENGINE_BASE_URL` defaults to `http://localhost:8000`; point it at the ML service reachable by the backend.
- `ML_MULTIMODAL_READ_TIMEOUT` defaults to `PT3M` (ISO-8601 duration) for CPU-based VOICE inference. The ML request runs outside the session database transaction; increase this timeout if the deployment's model latency requires it.
- Configure `CORS_ALLOWED_ORIGINS` as a comma-separated list of trusted browser frontend origins.
- `COOKIE_SECURE` defaults to `true`; use HTTPS and leave it enabled in production. For local HTTP-only development, it may be set to `false`.
- `TERMS_VERSION` and `PRIVACY_POLICY_VERSION` default to `v1`.
- `QUESTION_BANK_VERSION` selects the version seeded on a new database; sessions store the active version when they start.
- `AUDIO_STORAGE_DIR` defaults to `./data/audio` relative to the backend process working directory; keep this directory private and backed up according to your retention policy. Uploaded audio is encrypted before it is written.
- `AUDIO_MAX_SESSION_BYTES` defaults to `104857600` (100 MiB) and limits the single uploaded session recording. Spring multipart limits are configured to 100 MiB per file and 101 MiB per request.
- Voice uploads must be PCM WAV, mono, 16 kHz, and 16-bit. The frontend converts the continuous recording to this format; the backend validates and encrypts the file without transcoding.

The application uses `spring.jpa.hibernate.ddl-auto=update` to update the configured database schema. Back up and review production database changes before deploying schema updates.

Generate a development encryption key in PowerShell with:

```powershell
[Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))
```

### Database schema

The backend uses PostgreSQL. Hibernate's `spring.jpa.hibernate.ddl-auto=update` creates or updates tables and columns from the current entities when the backend starts. No SQL migration runner or migration scripts are used. Neon is a separate database: existing MySQL data is not transferred automatically, so migrate any data you need before switching and review the resulting PostgreSQL schema.

## Authentication and token behavior

The only public routes are the listed `POST /auth/...` operations. Every other route requires an access JWT:

```http
Authorization: Bearer <access-token>
```

Unauthenticated protected-route requests return HTTP 401. The backend validates the token; frontend route guards are not an authorization boundary. Session reads and mutations are owner-scoped: requests for another account's session return HTTP 404.

Login and refresh return JSON shaped like:

```json
{
  "message": "Login Successful",
  "token": "<access-token>"
}
```

The actual access-token value is a signed JWT. The refresh token is not returned in the JSON body; it is set in an `HttpOnly` cookie named `refreshToken`, scoped to `/auth`, with `SameSite=Strict`, a seven-day lifetime, and the `Secure` flag controlled by `COOKIE_SECURE`.

Access tokens last 15 minutes. The refresh token is rotated on each successful refresh and stored server-side only as a SHA-256 hash. A refresh-row lock serializes rotation. Reuse of an already-rotated token revokes the current refresh session. Access tokens are bound to the refresh-session row and token version; each protected API request checks that the session is still active, so logout and a subsequent login invalidate earlier access tokens immediately. This check requires a database lookup on authenticated requests.

### Profile, password, and account deletion

`GET /user/profile` returns the authenticated account's profile, including its email address. `PUT /user/profile` accepts the editable fields `firstName`, `lastName`, `dateOfBirth` (`YYYY-MM-DD`), `gender`, `maritalStatus`, and `employmentType`. The request is a full profile update: required demographic fields must be provided. The API does not accept email, password, role, verification, legal-consent, or server-managed fields for profile updates.

```json
{
  "firstName": "Jordan",
  "lastName": "Lee",
  "dateOfBirth": "1990-04-12",
  "gender": "OTHERS",
  "maritalStatus": "SINGLE",
  "employmentType": "EMPLOYED"
}
```

The enum values are `gender`: `MALE`, `FEMALE`, `OTHERS`; `maritalStatus`: `SINGLE`, `MARRIED`, `DIVORCED`, `WIDOWED`; `employmentType`: `STUDENT`, `SELF_EMPLOYED`, `EMPLOYED`, `UNEMPLOYED`, `OTHERS`, `RETIRED`. A successful profile update returns HTTP 200 with the saved profile; invalid fields return HTTP 400.

Before changing the password or deleting the account, request an action-specific email code with `POST /user/security/send-otp`. Include `{"action":"PASSWORD_CHANGE"}` to change the password or `{"action":"ACCOUNT_DELETION"}` to delete the account. The authenticated account's email receives a six-digit code that is valid only for the requested action. Codes expire after five minutes, have a 60-second resend cooldown, and are single-use; failed verification attempts are limited. Requesting a code for another action replaces the previous code.

To change the password, call `PUT /user/password` with the current password, new password, and email code:

```json
{
  "currentPassword": "current-password",
  "newPassword": "new-password-at-least-8-characters",
  "otp": "123456"
}
```

The current password and a `PASSWORD_CHANGE` code are both required. An `ACCOUNT_DELETION` code cannot change the password. A successful password change invalidates the account's refresh session; sign in again with the new password.

To permanently delete an account, call `DELETE /user/account` with:

```json
{
  "currentPassword": "current-password",
  "otp": "123456"
}
```

The request requires an `ACCOUNT_DELETION` code; a `PASSWORD_CHANGE` code cannot delete the account. The backend removes the account's assessment history, session turns and analyses, crisis events, encrypted audio metadata, OTP record, and refresh session in one database transaction. The account's audio-storage directory (including orphan files) is removed after the database transaction commits. On success the endpoint returns HTTP 204 and expires the refresh cookie. Audio-file cleanup failures are logged for operational follow-up; they do not restore the already deleted account. This deletion is permanent and cannot be undone.

The frontend keeps access tokens in JavaScript memory only; they are not written to `localStorage` or `sessionStorage` and are cleared on logout. A full page reload obtains a fresh access token through the `HttpOnly` refresh cookie. Protected API calls also attempt one refresh when the access token is missing or receives HTTP 401, then retry the original request once. Concurrent refresh attempts within the same page share one in-flight refresh request. Postman can retain the refresh cookie in its cookie jar; do not paste real credentials or token values into shared collections or source control.

Memory-only access-token storage reduces exposure to persistent token theft from browser storage, but it does not prevent an active same-origin XSS from issuing authenticated requests while a user is signed in. Continue to avoid unsafe HTML/script injection and keep frontend dependencies maintained.

## Registration consent

Account creation requires both the current Terms of Service and Privacy Policy to be accepted. The server rejects either value missing or `false`; successful registration stores each document version and acceptance timestamp. The current values are configured via `TERMS_VERSION` and `PRIVACY_POLICY_VERSION`. Updating a document requires deploying its new version value. Existing users are not automatically considered to have accepted a new version, so starting or resuming a session is blocked if their stored versions are outdated. An endpoint for existing users to renew consent is not implemented yet.

Email verification codes expire after five minutes, have a 60-second resend cooldown, and are invalidated after five incorrect verification attempts. Verification and resend operations lock an existing OTP record while updating it, so concurrent requests cannot bypass the attempt counter or overwrite one another's active code.

## OTP registration workflow

Complete these requests in order:

1. `POST /auth/send-otp` sends a six-digit OTP to the supplied email. Codes expire after five minutes; resending is rate-limited by a 60-second cooldown.
2. `POST /auth/verify-otp` verifies the actual code delivered to that inbox. Five failed attempts invalidate the code. Successful verification opens a 15-minute registration window.
3. `POST /auth/register` creates the account during that window. Both legal-consent booleans must be `true`.
4. `POST /auth/login` returns the access JWT and sets the refresh cookie.
5. Start an assessment session after login; no medical or family history forms are required.

The OTP must come from the email received during testing. There is no fixed dummy OTP or OTP in the API response.

## Assessment session lifecycle

Choose a pathway in the required `/session/start` request body:

```json
{"pathway":"VOICE"}
```

Use `"PHQ8"` for the direct questionnaire pathway. The selected value is returned with the session and cannot be changed. `VOICE` pins the active conversational question bank; `PHQ8` does not. Only one unfinished session (`DRAFT`, `IN_PROGRESS`, or `PAUSED`) is allowed per user. A second start returns HTTP 409 until that session is completed, resumed, or abandoned. Starting and resuming still require current Terms and Privacy Policy acceptance. Completing a `VOICE` session requires one answer per pinned question theme and its recording; the backend runs fusion and transcript screening before marking it complete. A flagged transcript pauses the session and withholds the assessment until the user resumes and completes again. If ASR produces no transcript, completion fails with HTTP 503 and saves no assessment rather than treating the screen as clear. Completing a `PHQ8` session requires all eight answer scores and never infers crisis from the total. The current voice question bank has seven themes. Abandoning does not require current consent, so the user can close an existing session.

Allowed lifecycle behavior:

| Operation | Accepted state | Result |
|---|---|---|
| Start | No unfinished session | Creates `IN_PROGRESS` (HTTP 201) with the requested pathway. |
| Find draft | Any | Returns the newest unfinished session (HTTP 200), or no body (HTTP 204). |
| Get session | Any existing owned session | Returns session data (HTTP 200). |
| Resume | `DRAFT`, `PAUSED`, or `IN_PROGRESS` | Sets/resets activity and returns `IN_PROGRESS` (HTTP 200). `IN_PROGRESS` is effectively idempotent. |
| Complete | `IN_PROGRESS` or `PAUSED`, pathway's required answers complete | For `PHQ8`, sets `COMPLETED`. For `VOICE`, runs ML analysis and the ASR crisis check first; a flagged transcript sets `PAUSED`, creates a crisis event, returns guidance/resources, and saves no assessment. Otherwise it saves the assessment and sets `COMPLETED` (HTTP 200). |
| Abandon | `DRAFT`, `IN_PROGRESS`, or `PAUSED` | Sets `ABANDONED` and retains the record (HTTP 200). |

There is currently no pause operation or API which creates a `DRAFT` session. The resume endpoint can nevertheless be exercised against an `IN_PROGRESS` session created by `/session/start`.

### Question bank and progression

`GET /questions/active` and `GET /session/{sessionId}/question/next` apply to `VOICE` sessions. The latter returns the next unanswered theme and server-selected phrasing, or `conversationComplete: true` when all pinned themes have been acknowledged. After the participant answers the displayed prompt, the client calls `POST /session/{sessionId}/question/answer` with that prompt's `questionVariantId`; this advances the sequence without uploading a clip. The backend initializes missing seeded themes/variants on application startup without overwriting existing question text. The initial content mirrors the current seven themes in `ml-engine/data/question_bank.json`. Set `QUESTION_BANK_VERSION` when bootstrapping a new database; an already active bank is used. `PHQ8` sessions use their separate numbered answer slots and do not use the conversational question bank.

### Text-turn submission

Text turns are not supported in either pathway. `VOICE` sessions accept audio only; `PHQ8` sessions submit eight scored answers through `/session/{sessionId}/phq8/answers` and never call the ML engine. The old text-turn endpoint remains only to return a clear conflict response to obsolete clients.

`GET /session/{sessionId}/turns` returns the authenticated owner's answered voice prompts in order. The prompt acknowledgements are not per-turn audio uploads; recording metadata is available from `GET /session/{sessionId}/audio`. Requests for another user's session return 404.

### Safety text and Crisis Support

The optional safety-text input is separate from interview answers and PHQ-8 scores. For an owned unfinished session on either pathway, submit it to:

`POST /session/{sessionId}/crisis`

with JSON `{"text":"I would like support."}`. The backend forwards the text to the ML engine's `/orchestrator/crisis` endpoint; it does not save the text or send it to assessment scoring. If flagged, the backend records a session-level crisis event, pauses the session, and returns guidance and active resources. A non-flagged result does not pause the session or create an event. If screening is unavailable, the request returns HTTP 503 without changing the session; the user can still open the support resources.

The persistent Crisis Support control can fetch resources at any time using authenticated `GET /crisis/resources`; it does not require the user to enter text or trigger a crisis flag. This endpoint returns active resources only. A positive automated signal is not a diagnosis or emergency assessment.

### Single interview recording and final assessment

The client displays one server-selected question at a time and keeps a single recorder running while the participant answers each question in sequence. After each answer, call `POST /session/{sessionId}/question/answer` with JSON `{"questionVariantId": 123}`; then fetch the next prompt. These calls record question progression only, not audio. The backend trusts these acknowledgements and cannot verify that each question was spoken in the final recording.

Once all prompts are answered, upload the complete recording:

`POST /session/{sessionId}/audio`

Use `multipart/form-data` with a single `file` part. The file must be PCM WAV, mono, 16 kHz, 16-bit, and no larger than `AUDIO_MAX_SESSION_BYTES` (100 MiB by default). The backend encrypts it with AES-256-GCM at `AUDIO_STORAGE_DIR/<sessionId>/session-audio.enc`. `GET /session/{sessionId}/audio` returns upload metadata; it never returns the audio bytes. A session accepts only one recording.

After uploading the recording, call `POST /session/complete/{sessionId}`. Before completing, the backend decrypts the WAV and requests one fusion inference with the opt-in crisis signal; the ML engine screens its ASR transcript in memory and returns only the crisis booleans, never the transcript. A positive signal pauses the session and returns resources without saving an assessment. After reviewing support, call `/session/resume/{sessionId}` and retry completion; the same recording is not screened again. When completion succeeds, call `POST /session/{sessionId}/assessment` to retrieve the assessment saved during completion. `GET /session/{sessionId}/assessment` reads the saved result.

### PHQ-8 text pathway

Start with `{"pathway":"PHQ8"}`. `GET /session/{sessionId}/phq8/answers` returns eight numbered answer slots; the application presenting the questionnaire supplies its approved item wording. Submit the eight corresponding response scores, in item order, with `PUT /session/{sessionId}/phq8/answers`:

```json
{"answers":[0,1,2,1,0,2,1,0]}
```

Each answer must be from 0 to 3. The backend encrypts each answer before persistence, requires all eight to complete the session, and sums them deterministically to a total from 0 to 24. It does not call any ML endpoint. PHQ-8 results use the standard score bands (`MINIMAL`, `MILD`, `MODERATE`, `MODERATELY_SEVERE`, `SEVERE`); the result probability is `null`.

Session response shape:

```json
{
  "id": 123,
  "status": "IN_PROGRESS",
  "pathway": "VOICE",
  "currentTurnNumber": 0,
  "startedAt": "2026-10-22T10:00:00",
  "lastActivityAt": "2026-10-22T10:00:00",
  "completedAt": null,
  "createdAt": "2026-10-22T10:00:00"
}
```

Timestamps are examples; actual values are generated by the server.

## Postman quick start

### Environment variables

Create a local Postman environment with:

| Variable | Example value |
|---|---|
| `baseUrl` | `http://localhost:8080` |
| `testEmail` | A disposable address in an inbox you control |
| `testPassword` | `LocalTestPass!2026` |
| `newPassword` | `LocalTestPass!2027` |
| `otp` | Leave empty; copy the latest code from your inbox. |
| `accessToken` | Leave empty; login/refresh scripts set it. |
| `sessionId` | Leave empty; the session-start script sets it. |
| `voiceSessionId` | Leave empty; save the VOICE session ID. |
| `phq8SessionId` | Leave empty; save the PHQ8 session ID. |
| `questionVariantId` | Set from the next-question response script below. |

Use a unique disposable address you control for `testEmail`; OTP codes are delivered by email and are not fixed dummy values. Keep secrets and real tokens in a private local Postman environment, not an exported/shared collection.

### Common Postman setup

- Set request body type to **raw → JSON** for requests with a body.
- For session requests add `Authorization: Bearer {{accessToken}}`.
- The refresh cookie is set by login and rotated by refresh. Postman normally stores and sends it automatically for the same host. If it does not, enable cookie handling for `localhost`; do not put the refresh token in a JSON body.
- For protected-request negative testing, omit the Authorization header; expect HTTP 401.

### 1. Send OTP

`POST {{baseUrl}}/auth/send-otp`

```json
{
  "email": "{{testEmail}}"
}
```

Expected: HTTP 200 and `"Otp Sent Successfully"`. Retrieve the OTP from the test inbox. A second send within the cooldown returns HTTP 429.

### 2. Verify OTP

`POST {{baseUrl}}/auth/verify-otp`

```json
{
  "email": "{{testEmail}}",
  "otp": "{{otp}}"
}
```

Copy the actual six-digit code from the test inbox into `otp`. Expected: HTTP 200 and `"OTP verified successfully"`.

### 3. Register

`POST {{baseUrl}}/auth/register`

```json
{
  "email": "{{testEmail}}",
  "password": "{{testPassword}}",
  "firstName": "Psyche",
  "lastName": "Test",
  "gender": "OTHERS",
  "maritalStatus": "SINGLE",
  "employmentType": "STUDENT",
  "dateOfBirth": "2000-01-15",
  "termsAccepted": true,
  "privacyPolicyAccepted": true
}
```

Expected: HTTP 200 and `"User registered successfully"`. `gender` accepts `MALE`, `FEMALE`, or `OTHERS`; `maritalStatus` accepts `SINGLE`, `MARRIED`, `DIVORCED`, or `WIDOWED`; `employmentType` accepts `STUDENT`, `SELF_EMPLOYED`, `EMPLOYED`, `UNEMPLOYED`, `OTHERS`, or `RETIRED`. The date must be in the past. To verify consent enforcement, send either consent field as `false` or omit it; expect HTTP 400. The email must have been OTP-verified and be inside the registration window.

### 4. Login

`POST {{baseUrl}}/auth/login`

```json
{
  "email": "{{testEmail}}",
  "password": "{{testPassword}}"
}
```

Expected: HTTP 200, a JSON `token`, and a `Set-Cookie` header for `refreshToken`. Add this Postman **Tests** script to store the access JWT:

```javascript
const body = pm.response.json();
pm.environment.set("accessToken", body.token);
```

### 5. Refresh access token

`POST {{baseUrl}}/auth/refresh`

No request body is needed. Send the `refreshToken` cookie set by login. Expected: HTTP 200, a new access token, and a rotated refresh cookie. Reuse of the old refresh cookie is rejected and revokes that refresh session. Update the Postman **Tests** script as for login so `accessToken` is replaced with the newly returned token.

### 6. Read and update the profile

`GET {{baseUrl}}/user/profile`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the account profile and email address.

`PUT {{baseUrl}}/user/profile`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{
  "firstName": "Psyche",
  "lastName": "Test",
  "dateOfBirth": "2000-01-15",
  "gender": "OTHERS",
  "maritalStatus": "SINGLE",
  "employmentType": "STUDENT"
}
```

Expected: HTTP 200 with the updated profile. This is a full update: include every field shown. Email is read-only.

### 7. Start a session

`POST {{baseUrl}}/session/start`

Headers: `Authorization: Bearer {{accessToken}}`.

Choose one pathway in the JSON body; use `VOICE` for the audio conversation or `PHQ8` for the text questionnaire:

```json
{"pathway":"VOICE"}
```

Expected: HTTP 201 and an `IN_PROGRESS` session response containing its immutable `pathway`. Add this **Tests** script to save its ID:

```javascript
const body = pm.response.json();
pm.environment.set("sessionId", body.id);
if (body.pathway === "VOICE") pm.environment.set("voiceSessionId", body.id);
if (body.pathway === "PHQ8") pm.environment.set("phq8SessionId", body.id);
```

Starting another session before finishing or abandoning this one returns HTTP 409. If current legal consent is missing or out of date, start returns HTTP 403.

Test the `VOICE` and `PHQ8` paths in separate sessions. Finish or abandon the first session before starting the second; the backend allows only one unfinished session per account.

### 8. List sessions and find the unfinished session

`GET {{baseUrl}}/session`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the authenticated user's session records (an empty JSON array if none exist).

`GET {{baseUrl}}/session/draft`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the current unfinished session, or HTTP 204 with no body if none exists.

### 9. Get the active question bank (VOICE only)

Skip the question-bank and next-question requests for a `PHQ8` session.

`GET {{baseUrl}}/questions/active`

Headers: `Authorization: Bearer {{accessToken}}`

Expected: HTTP 200 with the bank version and variants. Use the next-question route below to get the server-selected prompt for a session.

### 10. Get the next question (VOICE only)

`GET {{baseUrl}}/session/{{sessionId}}/question/next`

Headers: `Authorization: Bearer {{accessToken}}`

Expected: HTTP 200 with the next question. Add this Tests script to save its ID for the answer acknowledgement:

```javascript
const body = pm.response.json();
if (body.question) pm.environment.set("questionVariantId", body.question.id);
```

When every active theme has been answered, `conversationComplete` is `true` and `question` is null.

### 11. Verify free-form text turns are rejected

The old text-turn route is retained only to return HTTP 409. It never saves a turn or calls the ML engine. Use one session recording for `VOICE` and scored answers for `PHQ8`.

`POST {{baseUrl}}/session/{{sessionId}}/turns`

Headers: `Authorization: Bearer {{accessToken}}`

```json
{
  "questionVariantId": 1,
  "responseText": "Dummy test text."
}
```

Expected: HTTP 409 for an owned in-progress session; no turn is saved.

### 12. Acknowledge each answered prompt

After the participant answers the displayed prompt while the continuous recording is running, advance the prompt sequence:

`POST {{baseUrl}}/session/{{sessionId}}/question/answer`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{"questionVariantId": {{questionVariantId}}}
```

Expected: HTTP 200. Call `/question/next` again and repeat until all themes are answered. This records prompt progression only; it does not upload an audio clip or verify speech content.

### Optional safety text and Crisis Support

Submit an optional safety-text check for an unfinished session:

`POST {{baseUrl}}/session/{{sessionId}}/crisis`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{"text":"I would like support."}
```

Expected: HTTP 200 with `crisisDetected`, `sessionStatus`, `guidance`, and `resources`. A positive screen changes the session to `PAUSED` and returns resources; a negative screen leaves it unchanged. The text is sent only to `/orchestrator/crisis`, is not stored, and is not included in assessment scoring.

For the persistent Crisis Support control, request resources without submitting safety text:

`GET {{baseUrl}}/crisis/resources`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the active support resources. This works independently of session status and crisis screening.

### Read answered prompts

`GET {{baseUrl}}/session/{{sessionId}}/turns`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the answered prompts in order. Audio is stored once at session level, not on individual turns.

### Upload the single interview recording

For upload/storage validation only, this command creates a short, silent PCM WAV. Silent audio is not suitable for a successful model assessment; use a non-silent recording of the complete interview for that.

```powershell
python -c "import wave,struct; w=wave.open('dummy.wav','wb'); w.setparams((1,2,16000,1600,'NONE','not compressed')); w.writeframes(b''.join(struct.pack('<h',0) for _ in range(1600))); w.close()"
```

After all themes are answered, send:

`POST {{baseUrl}}/session/{{sessionId}}/audio`

Headers: `Authorization: Bearer {{accessToken}}`.

Choose **Body → form-data** and add one `file` part; select the complete interview WAV. Do not manually set the multipart `Content-Type` header: Postman must add its boundary. Expected: HTTP 201 with session-audio metadata. A second upload for the same session returns HTTP 409.

`GET {{baseUrl}}/session/{{sessionId}}/audio`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the stored file's metadata, not its audio bytes.

### Generate and retrieve final assessment

After all themes are answered and the single recording is uploaded, call `POST {{baseUrl}}/session/complete/{{sessionId}}`. On successful completion, the response includes `crisisDetected:false` and `crisisScreeningPerformed:true`. If ASR returns no transcript, expect HTTP 503; the session remains unfinished and no assessment is saved. If a crisis is flagged, expect HTTP 200 with `status:"PAUSED"`, `crisisDetected:true`, guidance, and resources; no assessment is saved. Review the support response, call `POST {{baseUrl}}/session/resume/{{sessionId}}`, and retry completion. This records the user's resume action and avoids screening the same recording again. Once completion succeeds, call `POST {{baseUrl}}/session/{{sessionId}}/assessment` with the access token and no body to retrieve the result saved during completion. The assessment endpoint returns HTTP 201; scores and severity depend on model output:

```json
{
  "id": 12,
  "sessionId": 34,
  "pathway": "VOICE",
  "score": 0.62,
  "probability": 0.62,
  "severity": "MODERATE",
  "explanation": "Example only: generated by the configured model.",
  "analyses": [
    {"modality": "FUSION", "score": 0.62, "probability": 0.62}
  ],
  "completedAt": "2026-01-01T12:00:00"
}
```

This response is illustrative only, not a model score. If WAV validation fails or the ML engine is unavailable, the endpoint returns HTTP 503 and saves no result. Once a result exists, `GET {{baseUrl}}/session/{{sessionId}}/assessment` returns it without re-running inference.

### PHQ-8 answer and assessment flow

After completing or abandoning the `VOICE` session, create a separate session using `{"pathway":"PHQ8"}` and save its ID as `phq8SessionId`. Do not send audio or use the voice question routes for this session.

`GET {{baseUrl}}/session/{{phq8SessionId}}/phq8/answers`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with eight numbered slots and allowed scores `[0,1,2,3]`. The backend supplies slot numbers, not questionnaire wording; display the approved PHQ-8 wording in the client.

`PUT {{baseUrl}}/session/{{phq8SessionId}}/phq8/answers`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{"answers":[0,1,2,1,0,2,1,0]}
```

Expected: HTTP 200 with the eight saved scores. Each score is an integer from 0 to 3, in item order. The sample values are fabricated test data. GET the answers again to confirm persistence, then complete and score the session:

1. `POST {{baseUrl}}/session/complete/{{phq8SessionId}}` — expect HTTP 200 and `COMPLETED`.
2. `POST {{baseUrl}}/session/{{phq8SessionId}}/assessment` with no body — expect HTTP 201; this deterministic calculation does not call the ML engine.
3. `GET {{baseUrl}}/session/{{phq8SessionId}}/assessment` — expect HTTP 200 with the saved result.

The sample answers sum to 7, so the expected severity is `MILD`. Scores range from 0–24; severity bands are documented in **PHQ-8 text pathway** above.

### 13. Get a session by ID

`GET {{baseUrl}}/session/{{sessionId}}`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 200 with the session. An ID that is absent or belongs to another user returns HTTP 404.

### 14. Resume a session

`POST {{baseUrl}}/session/resume/{{sessionId}}`

Headers: `Authorization: Bearer {{accessToken}}`. No request body.

Expected: HTTP 200 with the session in `IN_PROGRESS`. Test this immediately after starting and before completing/abandoning the session. Only an owned unfinished session can be resumed; current legal consent is required.

### 15. Complete a session

`POST {{baseUrl}}/session/complete/{{sessionId}}`

Headers: `Authorization: Bearer {{accessToken}}`. No request body.

This is the same completion request already used in the `VOICE` and `PHQ8` flows above; do not send it again for an already completed session. It returns HTTP 200 with status `COMPLETED` and a `completedAt` timestamp after all required inputs are saved: one response for every active theme in `VOICE`, or all eight scores in `PHQ8`. Otherwise HTTP 409 explains the prerequisite. A completed session cannot be resumed or abandoned.

### 16. Abandon a session

To test abandonment separately, create another session after completing the first one, then save its new ID to `sessionId` using the start script above.

`POST {{baseUrl}}/session/abandon/{{sessionId}}`

Headers: `Authorization: Bearer {{accessToken}}`. No request body.

Expected: HTTP 200 with status `ABANDONED`. The record remains stored, but it is no longer an unfinished session.

### 17. Delete a session

Use the ID of an owned completed or abandoned test session. This permanently deletes the session and its associated database records/audio; do not use an account or session containing data you need to keep.

`DELETE {{baseUrl}}/session/{{sessionId}}`

Headers: `Authorization: Bearer {{accessToken}}`.

Expected: HTTP 204 with no body. A subsequent `GET /session/{{sessionId}}` returns HTTP 404.

### 18. Request a password-change code

`POST {{baseUrl}}/user/security/send-otp`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{
  "action": "PASSWORD_CHANGE"
}
```

Expected: HTTP 200; copy the six-digit code from the account email inbox into `otp`. This code is valid only for password change, is single-use, expires after five minutes, and has a 60-second resend cooldown.

### 19. Change the password (optional)

`PUT {{baseUrl}}/user/password`

Headers: `Authorization: Bearer {{accessToken}}`.

```json
{
  "currentPassword": "{{testPassword}}",
  "newPassword": "{{newPassword}}",
  "otp": "{{otp}}"
}
```

Request a fresh `PASSWORD_CHANGE` code immediately before this request. Expected: HTTP 204 with no body and an expired refresh cookie. The change revokes refresh sessions; log in again with `newPassword` and update `testPassword` in the local Postman environment before continuing.

### 20. Logout

`POST {{baseUrl}}/auth/logout`

No request body is needed. Send the current `refreshToken` cookie. Expected: HTTP 200 and an expired `refreshToken` cookie. The access token associated with that refresh session is invalid immediately. Verify by calling `GET {{baseUrl}}/session/draft` with the old `accessToken`; expect HTTP 401. Logout also succeeds and clears the cookie if no cookie is present.

### 21. Delete the test account (optional, destructive)

Make this the final test and use only a disposable account: deletion is permanent and removes that account's sessions and associated data.

`DELETE {{baseUrl}}/user/account`

Headers: `Authorization: Bearer {{accessToken}}`.

If you already tested logout, log in again first to obtain a valid access token and refresh cookie.

Request an `ACCOUNT_DELETION` code immediately before this request. If you have just requested a password-change code, wait until the resend cooldown expires before requesting the deletion code; the newly issued code replaces the previous one. Then send:

```json
{
  "currentPassword": "{{testPassword}}",
  "otp": "{{otp}}"
}
```

Expected: HTTP 204 with no body and an expired refresh cookie. The access token is no longer usable.

## Typical error responses

Most application errors are plain-text messages. Validation errors are JSON maps from field name to error text.

| HTTP status | Examples |
|---|---|
| 400 | Malformed JSON, invalid request fields, invalid/expired OTP, missing/false consent, or invalid PHQ-8 scores. |
| 401 | Missing or invalid access JWT, invalid refresh token, invalid login credentials. |
| 403 | Email is not verified for registration; current legal consent is required for session start/resume. |
| 404 | Session does not exist or is owned by another user. |
| 409 | Account already exists; an unfinished session already exists; invalid lifecycle transition; response submitted to a non-next question; session completed before all active question themes were answered; a crisis-paused session must be resumed before completion. |
| 429 | OTP resend requested before the cooldown has elapsed. |
| 503 | Voice ML analysis or safety screening is unavailable, ASR produced no transcript, or an invalid result was returned; completion is rolled back and no assessment or crisis-state change is saved. |

## Postman negative and error-case cookbook

Use the local Postman environment from **Postman quick start**. All data below is fabricated; do not use real personal or health information. For protected routes, set `Authorization` to `Bearer {{accessToken}}`. Do not send an access token as a query parameter or request-body field. Most handled application errors return plain text; bean-validation failures return a JSON object mapping field names to messages.

### Authentication errors

| Endpoint | Negative test setup / request | Expected result |
|---|---|---|
| `POST /auth/send-otp` | `{"email":"not-an-email"}` | `400 Bad Request`; validation JSON includes an email error. |
| `POST /auth/send-otp` | Resend to the same unverified email within 60 seconds. | `429 Too Many Requests`; wait 60 seconds before retrying. |
| `POST /auth/send-otp` | Request OTP for already registered `{{testEmail}}`. | `409 Conflict`, user already exists. |
| `POST /auth/verify-otp` | `{"email":"{{testEmail}}","otp":"12"}` | `400 Bad Request`; OTP must be six digits. |
| `POST /auth/verify-otp` | Send a six-digit value other than the email code. Repeat up to five times to burn the code. | `400 Bad Request`; after five failed attempts request a new OTP. Expired OTP also returns 400. |
| `POST /auth/register` | Submit a valid registration body for a fresh email without verifying an OTP for it. | `403 Forbidden`, `Email not verified`. |
| `POST /auth/register` | Use valid registration fields but set either consent field to `false`. | `400 Bad Request`; no account is created. |
| `POST /auth/register` | Register the same email again after successful registration. | `409 Conflict`, user already exists. |
| `POST /auth/login` | `{"email":"{{testEmail}}","password":"WrongPassword!2026"}` | `401 Unauthorized`, invalid credentials. |
| `POST /auth/login` | Omit `password` or send a blank password. | `400 Bad Request`; validation JSON identifies the password field. |
| `POST /auth/refresh` | Remove the `refreshToken` cookie in Postman's cookie manager, then send the request. | `401 Unauthorized`, invalid refresh token. |
| `POST /auth/refresh` | Save the old refresh cookie before a successful refresh, then resend that old cookie after rotation. | `401 Unauthorized`; replay revokes the refresh session, so log in again. |
| `POST /auth/logout` | Send with no refresh cookie. | `200 OK`; logout is idempotent and expires the cookie. |

Use this valid-shaped registration body with a unique, unverified email to test the verification gate:

```json
{
  "email": "psyche.unverified@example.com",
  "password": "LocalTestPass!2026",
  "firstName": "Test",
  "lastName": "User",
  "gender": "OTHERS",
  "maritalStatus": "SINGLE",
  "employmentType": "STUDENT",
  "dateOfBirth": "2000-01-15",
  "termsAccepted": true,
  "privacyPolicyAccepted": true
}
```

To test consent validation, verify a different fresh email, then send the regular registration body with `"termsAccepted": false` (or `"privacyPolicyAccepted": false`). Expect HTTP 400. A fixed dummy OTP does not exist: use the code delivered to the configured test inbox. OTP codes expire after five minutes, and successful verification allows registration for 15 minutes.

### Protected-route errors

| Endpoint | Negative test setup / request | Expected result |
|---|---|---|
| Any protected endpoint | Remove `Authorization` or use `Bearer invalid-token`. | `401 Unauthorized`. |
| `PUT /user/profile` | Omit a required profile field, use an invalid enum, or submit a future birth date. | `400 Bad Request`. |
| `PUT /user/password` | Use an incorrect current password, invalid/expired OTP, or a new password shorter than eight characters. | `401 Unauthorized` for incorrect credentials; `400 Bad Request` for invalid input/OTP. |
| `DELETE /user/account` | Use an incorrect current password, invalid/expired OTP, or OTP with fewer than six digits. | `401 Unauthorized` for incorrect credentials; `400 Bad Request` for invalid input/OTP. |
| `PUT /user/password` | Submit an `ACCOUNT_DELETION` code. | `400 Bad Request`; the action-specific code is rejected and remains valid for account deletion until it expires or is replaced. |
| `DELETE /user/account` | Submit a `PASSWORD_CHANGE` code. | `400 Bad Request`; the action-specific code is rejected and remains valid for password change until it expires or is replaced. |
| `POST /user/security/send-otp` | Request another action-specific code within 60 seconds. | `429 Too Many Requests`. |
| `DELETE /session/{sessionId}` | Use a nonexistent session ID or one owned by another test account. | `404 Not Found`. |

### Session and question-flow errors

| Endpoint | Negative test setup / request | Expected result |
|---|---|---|
| `POST /session/start` | Omit `pathway` or set it to an unsupported value. | `400 Bad Request`; new sessions require `VOICE` or `PHQ8`. |
| `POST /session/start` | Start once, then start again without completing or abandoning the first session. | `409 Conflict`; resume or abandon the existing session first. |
| `POST /session/start` or `/session/resume/{sessionId}` | Change server `TERMS_VERSION` or `PRIVACY_POLICY_VERSION` after acceptance, restart, and try the request. Restore the original values after testing. | `403 Forbidden`; the user must accept the currently configured legal-document versions. There is no consent-renewal endpoint yet. |
| `GET /session/draft` | Call with no unfinished session. | `204 No Content` with an empty body. |
| `GET /session/{sessionId}` | Use nonexistent numeric ID `99999999` or an ID owned by a different test account. | `404 Not Found`; the API does not reveal whether another user's session exists. |
| `POST /session/resume/{sessionId}` | Use a nonexistent/other user's ID. | `404 Not Found`. |
| `POST /session/resume/{sessionId}` | Try to resume a `COMPLETED` or `ABANDONED` session. | `409 Conflict`; only unfinished sessions can be resumed. |
| `POST /session/complete/{sessionId}` | Complete a `VOICE` session before answering every question theme. | `409 Conflict`; answer one question from every active theme first. |
| `POST /session/complete/{sessionId}` | Complete a `PHQ8` session before saving all eight answers. | `409 Conflict`; submit all eight answer scores first. |
| `PUT /session/{sessionId}/phq8/answers` | Submit fewer/more than eight answers, a null score, or a score outside `0`-`3`. | `400 Bad Request`. |
| `GET` or `PUT /session/{sessionId}/phq8/answers` | Use a session that is not on the `PHQ8` pathway. | `409 Conflict`. |
| `POST /session/{sessionId}/turns` | Submit a text turn in either supported pathway. | `409 Conflict`; use audio for `VOICE` or PHQ-8 answer scores for `PHQ8`. |
| `POST /session/complete/{sessionId}` | Call again after completion. | `409 Conflict`; only in-progress or paused sessions can be completed. |
| `POST /session/abandon/{sessionId}` | Abandon a completed/already abandoned session. | `409 Conflict`; only unfinished sessions can be abandoned. |
| `GET /questions/active` | Omit the access token. | `401 Unauthorized`. |
| `GET /session/{sessionId}/question/next` | Use a nonexistent/other user's session ID. | `404 Not Found`. |
| `GET /session/{sessionId}/question/next` | Use a completed/abandoned session. | `409 Conflict`. For a `PAUSED` session expect HTTP 200 with `available:false`, not an error. |

To test the duplicate-session error, start once and repeat `/session/start` without first completing or abandoning. No API is provided to directly toggle legal-consent state, so the stale-consent test requires changing the configured version and restarting the backend.

### Text-turn rejection

`POST /session/{{sessionId}}/turns` is not supported; it returns HTTP 409 for both pathways. Use the audio upload for `VOICE` or the PHQ-8 answers endpoint for `PHQ8`.

Send any JSON body, for example `{"responseText":"Dummy test text."}`. For an owned in-progress session expect HTTP 409 and verify no turn was added. This retired route does not validate/save text responses or trigger crisis detection.

### Audio and final-assessment errors

| Negative test request | Expected result |
|---|---|
| Upload without the `file` part or with an empty file. | `400 Bad Request` (or a multipart binding error). |
| Upload a `.txt` file, a non-audio content type, or bytes that do not match the declared audio signature. | `400 Bad Request`; no turn should be saved. |
| Upload a valid WAV but use a different question ID from the next-question response. | `409 Conflict`; no audio turn is saved. |
| Upload audio to another user's session, a completed/paused session, or a `PHQ8` session. | `404 Not Found` / `409 Conflict`, respectively. |
| Upload a WAV with unsupported sample rate, channel count, bit depth, or malformed PCM data. | `400 Bad Request`; no audio turn is saved. |
| Call `POST /session/{{sessionId}}/assessment` before completion. | `409 Conflict`; complete the session first. |
| Generate a `VOICE` assessment after completion while a stored WAV is invalid or `/fusion/multimodal` is unavailable. | `503 Service Unavailable`; no assessment result is saved. Restore valid audio/the ML service and retry. |
| Generate a `PHQ8` assessment after all eight answers are saved while the ML service is unavailable. | Assessment still succeeds; PHQ-8 scoring is deterministic and does not call the ML service. |
| Call `GET /session/{{sessionId}}/assessment` before a result has been generated, or use another user's session ID. | `404 Not Found`. |

### Example error bodies

Validation failures return a JSON field map (exact wording depends on the invalid field):

```json
{"answers[0]":"must be less than or equal to 3"}
```

Handled application errors generally return plain text. In Postman, assert the HTTP status and relevant field/message rather than byte-for-byte error text. Audio uploads use multipart form-data; assessment generation has no request body. `VOICE` assessment generation requires valid PCM WAV and the ML engine, while `PHQ8` assessment generation does not call the ML engine.

## Running and testing

### Automated backend tests

From the repository root on Windows, run the complete backend test suite:

```powershell
.\backend\mvnw.cmd -f backend\pom.xml test
```

The automated suite covers backend behavior and selected HTTP/security integration; it is not a full end-to-end test of every route. To exercise every route over HTTP, use the **Postman quick start** above with a disposable account and execute each applicable request in order:

| Endpoint group | Requests to exercise |
|---|---|
| Public authentication | `POST /auth/send-otp`, `/auth/verify-otp`, `/auth/register`, `/auth/login`, `/auth/refresh`, and `/auth/logout`. |
| Account | `GET` and `PUT /user/profile`, `POST /user/security/send-otp`, `PUT /user/password`, and `DELETE /user/account` (the last two require a fresh OTP; account deletion is destructive). |
| Session lifecycle | `POST /session/start`, `GET /session`, `/session/draft`, and `/session/{sessionId}`, `POST /session/resume/{sessionId}`, `/session/complete/{sessionId}`, `/session/abandon/{sessionId}`, and `DELETE /session/{sessionId}`. |
| VOICE | `GET /questions/active`, `GET /session/{sessionId}/question/next`, `POST /session/{sessionId}/question/answer`, both `GET` and `POST /session/{sessionId}/turns` (the POST intentionally returns 409), both `GET` and `POST /session/{sessionId}/audio`, and both `POST` and `GET /session/{sessionId}/assessment`. |
| PHQ-8 | Both `GET` and `PUT /session/{sessionId}/phq8/answers`, then `POST /session/complete/{sessionId}`, `POST /session/{sessionId}/assessment`, and `GET /session/{sessionId}/assessment`. |
| Safety support | `POST /session/{sessionId}/crisis` and `GET /crisis/resources`. |

Use separate sessions for VOICE and PHQ-8. A successful VOICE assessment requires a valid, non-silent recording, all prompt acknowledgements, and a ready ML engine; safety-text responses depend on the configured crisis classifier. Use a disposable account for the password-change, account-deletion, and session-deletion checks. The account deletion request must be the final account test.

### Run the complete local stack with Docker Compose

Create a root-level `.env` file (it is git-ignored) with database credentials, distinct 32-byte Base64 `JWT_SECRET` and `ENCRYPTION_KEY` values, and SMTP credentials required for OTP email. Do not commit this file. For local HTTP development, Compose defaults `COOKIE_SECURE` to `false`; use HTTPS and set it to `true` outside local development.
The model manifest and serialized model artifacts are checked into `ml-engine/models`. The ML Docker build verifies that the manifest and all referenced artifacts exist; if you intentionally regenerate the models, run `python ml-training/code/export_production_models.py` first.
The backend uses the existing MySQL Docker volume. The schema was updated before removing the one-time migration tooling; keep that volume when restarting the stack. A new empty volume will be initialized by Hibernate from the current entities.

From the repository root:

```powershell
docker compose up --build -d
docker compose ps
docker compose logs -f backend
```

The backend is available at `http://localhost:8080`; use this as `baseUrl` in Postman. MySQL data, encrypted session audio, and downloaded Hugging Face model files are stored in named Docker volumes. The ML container downloads its required transformer models on first startup, so it needs outbound network access and can take several minutes to become healthy. The frontend is not included in this API stack. To stop the containers while preserving data, run `docker compose down`; `docker compose down -v` also deletes the database, audio, and model-cache volumes.

### Run the API directly

To run outside Compose, start MySQL and the ML engine separately, set the required environment variables from **Requirements and configuration**, and set `ML_ENGINE_BASE_URL` to the ML engine's reachable URL. Then run the API from the `backend` directory:

```powershell
.\mvnw.cmd spring-boot:run
```

## Security and deployment notes

- Use HTTPS in production and keep the refresh cookie `Secure`, `HttpOnly`, and `SameSite=Strict`.
- Restrict credentialed CORS to the exact trusted frontend origins.
- Keep `JWT_SECRET`, `ENCRYPTION_KEY`, database credentials, and mail credentials out of source control and exported Postman collections.
- Refresh cookies are browser credentials; protect the `/auth/refresh` and `/auth/logout` routes with deployment-level CSRF/origin controls appropriate to the deployed frontend topology. `SameSite=Strict` and CORS are useful controls, not a substitute for reviewing the complete production deployment.
- Access JWT revocation incurs a database lookup per protected request; monitor its latency and database health.
