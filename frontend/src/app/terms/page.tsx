import Navbar from "@/components/layout/Navbar";
import TermsContent from "@/components/terms/TermsContent";
import Footer from "@/components/layout/Footer";

export default function TermsPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-4 p-4 sm:p-6">
      <Navbar />
      <TermsContent />
      <Footer />
    </main>
  );
}
