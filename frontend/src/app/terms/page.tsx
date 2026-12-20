import Navbar from "@/components/layout/Navbar";
import TermsContent from "@/components/terms/TermsContent";
import Footer from "@/components/layout/Footer";
import { CloseLegalLink } from "@/components/legal/CloseLegalLink";

export default function TermsPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-col gap-4 p-4 pt-24 sm:p-6 sm:pt-24">
      <Navbar />
      <CloseLegalLink documentName="Terms of Service" />
      <TermsContent />
      <Footer />
    </main>
  );
}
