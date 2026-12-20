export function TermsContent() {
  return (
    <section className="w-full space-y-6 rounded-2xl border border-neutral-200 bg-white p-6 text-left text-sm leading-7 text-neutral-700 sm:p-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-widest text-[#4F735C]">PsycheAI</p>
        <h1 className="mt-2 text-2xl font-semibold text-[#2F2F2F]">Terms of Service</h1>
        <p className="mt-2 text-xs text-neutral-500">Last updated: December 20, 2026</p>
      </header>

      <p>
        These terms explain the conditions for using PsycheAI. By creating an account or using
        the service, you agree to them. If you do not agree, do not use the service.
      </p>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">1. Screening is not medical care</h2>
        <p>
          PsycheAI provides informational mental-health screening, including voice-based and
          questionnaire pathways. Results are not a diagnosis, medical advice, or a treatment
          plan. Do not use the service as a substitute for a qualified health professional.
          PsycheAI is not an emergency service; if you or someone else is in immediate danger,
          contact local emergency services or a trusted crisis-support provider.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">2. Your account</h2>
        <p>
          Provide accurate account information, keep your password and verification codes
          private, and tell us promptly if you believe your account has been accessed without
          permission. You are responsible for activity carried out through your account.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">3. Using screening features</h2>
        <p>
          You choose whether to complete a voice interview or the PHQ-8 questionnaire. Voice
          interviews require microphone access and upload of a recording for analysis. Optional
          safety-check text is handled separately from screening scores. Submit only information
          you are comfortable sharing and do not submit another person’s information without
          permission.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">4. Acceptable use</h2>
        <p>
          Do not misuse the service, interfere with its operation, attempt to access another
          person’s account or data, or use it for unlawful purposes. We may restrict access when
          needed to protect users, the service, or its security.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">5. Availability and changes</h2>
        <p>
          Features may change or be temporarily unavailable. Screening results depend on the
          information and recording you provide and should be interpreted with appropriate
          professional guidance.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">6. Account closure</h2>
        <p>
          You may request permanent account deletion from Account Settings. Deletion removes
          associated account data as described in the Privacy Policy. Some information may need
          to be retained where required by law or for legitimate security purposes.
        </p>
      </section>

      <section>
        <h2 className="font-semibold text-[#2F2F2F]">7. Contact and updates</h2>
        <p>
          We may update these terms as the service changes. The version and acceptance time
          applicable to your account are recorded when you register. Review this page for the
          current terms before continuing to use PsycheAI.
        </p>
      </section>
    </section>
  );
}

export default TermsContent;
