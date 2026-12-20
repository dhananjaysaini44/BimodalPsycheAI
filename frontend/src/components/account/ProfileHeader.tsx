import { User } from "lucide-react";

export function ProfileHeader() {
  return (
    <header className="flex flex-wrap items-center justify-between gap-4 rounded-3xl bg-white/90 p-6 shadow-sm backdrop-blur-md">
      <div className="flex items-center gap-4">
        <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#2F2F2F] text-[#F2EDE7]">
          <User className="h-6 w-6" />
        </span>
        <div>
          <h1 className="font-serif italic text-2xl text-[#2F2F2F]">Account Settings</h1>
          <p className="text-xs text-[#2F2F2F]/65">
            Manage your PsycheAI research profile and security preferences
          </p>
        </div>
      </div>
      <span className="rounded-full bg-[#4F735C] px-3.5 py-1.5 text-xs font-medium text-[#F2EDE7]">
        Verified Researcher
      </span>
    </header>
  );
}

export default ProfileHeader;
