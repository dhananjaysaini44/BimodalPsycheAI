export function DataProtectionSection() {
  return (
    <section className="w-full space-y-3 rounded-2xl border border-neutral-200 bg-white p-6 text-sm leading-7 text-neutral-700 sm:p-8">
      <h2 className="text-lg font-semibold text-[#2F2F2F]">Protecting sensitive information</h2>
      <p>
        PsycheAI uses authenticated sessions and protected account actions to help safeguard
        personal data. Assessment recordings and text are used to provide the screening features
        you request. Do not share passwords or one-time security codes with anyone.
      </p>
      <p>
        No online service can guarantee absolute security. If you suspect unauthorized access,
        change your password and use the account-security options as soon as possible.
      </p>
    </section>
  );
}

export default DataProtectionSection;
