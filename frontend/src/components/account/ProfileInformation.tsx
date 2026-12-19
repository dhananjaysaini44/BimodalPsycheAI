export function ProfileInformation() {
  return (
    <section className="rounded-3xl bg-[#2F2F2F] p-6 text-[#F2EDE7] shadow-lg">
      <h2 className="text-base font-semibold">Profile Information</h2>
      <p className="mt-1 text-xs text-neutral-400">
        Your current account details
      </p>

      <div className="mt-5 space-y-3 text-sm">
        <div className="flex items-center justify-between rounded-2xl bg-white/10 px-4 py-3">
          <span className="text-xs text-neutral-300">Display Name</span>
          <span className="font-medium text-white">Researcher</span>
        </div>
        <div className="flex items-center justify-between rounded-2xl bg-white/10 px-4 py-3">
          <span className="text-xs text-neutral-300">Email</span>
          <span className="font-medium text-white">researcher@psycheai.org</span>
        </div>
        <div className="flex items-center justify-between rounded-2xl bg-white/10 px-4 py-3">
          <span className="text-xs text-neutral-300">Role</span>
          <span className="font-medium text-white">Participant</span>
        </div>
      </div>
    </section>
  );
}

export default ProfileInformation;
