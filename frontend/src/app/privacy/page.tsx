import Navbar from "@/components/layout/Navbar";
import PrivacyContent from "@/components/privacy/PrivacyContent";
import DataProtectionSection from "@/components/privacy/DataProtectionSection";
import Footer from "@/components/layout/Footer";

export default function PrivacyPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-4 p-4 sm:p-6">
      <Navbar />
      <PrivacyContent />
      <DataProtectionSection />
      <Footer />
    </main>
  );
}
