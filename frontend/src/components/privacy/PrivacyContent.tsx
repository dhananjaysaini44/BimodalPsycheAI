export function PrivacyContent() {
  return (
    <section className="w-full space-y-6 rounded-2xl border border-neutral-200 bg-white p-6 text-left text-sm leading-7 text-neutral-700 sm:p-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-widest text-[#4F735C]">PsycheAI</p>
        <h1 className="mt-2 text-2xl font-semibold text-[#2F2F2F]">Privacy Policy</h1>
        <p className="mt-2 text-xs text-neutral-500">Last updated: December 20, 2026</p>
      </header>

      <p>
        This policy describes the information PsycheAI uses to provide account and screening
        features. Mental-health information is sensitive; share only what you choose to provide.
      </p>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Information you provide</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li>Account details such as your email, name, date of birth, and profile selections.</li>
          <li>Your PHQ-8 answers, voice-session prompts, and screening results.</li>
          <li>Voice recordings you choose to make and upload for a voice screening.</li>
          <li>Optional text submitted to the separate safety-check feature.</li>
          <li>Verification codes and security information used to protect your account.</li>
        </ul>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">How information is used</h2>
        <p>
          Information is used to create and secure your account, deliver screening features,
          process your answers or recording, produce and display results, provide requested
          safety resources, and respond to account-security actions. Optional safety-check text
          is not included in the PHQ-8 or voice screening score.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Voice and automated processing</h2>
        <p>
          If you choose a voice screening, your recording is uploaded for speech and audio
          analysis and may be processed by the machine-learning service used by PsycheAI.
          Automated results are informational only, may be inaccurate, and are not a clinical
          diagnosis. Do not start a recording unless you are comfortable with this processing.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Storage and service providers</h2>
        <p>
          Account and screening information is stored to operate the service and show your
          sessions and results. PsycheAI uses service providers for infrastructure, email
          verification, and machine-learning processing. Information is shared with them only
          as needed to provide those features, protect the service, or meet legal obligations.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Cookies and account security</h2>
        <p>
          PsycheAI uses an HttpOnly refresh-token cookie to maintain your sign-in session.
          Access tokens are held in browser memory. Keep your password and email security codes
          private, and sign out when using a shared device.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Retention and deletion</h2>
        <p>
          Information is kept while needed to provide the service and maintain your account.
          You can request permanent deletion in Account Settings; the account and associated
          screening data are then removed. Backups or records required for security or legal
          reasons may be retained for a limited period where necessary.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">Your choices</h2>
        <p>
          You may choose not to provide optional safety text or to grant microphone permission.
          You can review or update editable profile details in Account Settings and can stop
          using the service at any time.
        </p>
      </section>

      <p className="border-t border-neutral-200 pt-4 text-xs text-neutral-500">
        Review this policy before using PsycheAI. The version and acceptance time applicable
        to your account are recorded during registration.
      </p>
    </section>
  );
}

export default PrivacyContent;
