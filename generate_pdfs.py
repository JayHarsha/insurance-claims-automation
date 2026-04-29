import os
from fpdf import FPDF
import random
from datetime import datetime

class ClaimPDF(FPDF):
    def header(self):
        # 1. Draw a professional page border (Dark Green)
        self.set_draw_color(46, 117, 86)
        self.set_line_width(0.8)
        self.rect(5, 5, 200, 287) # A4 is 210x297mm

        # 2. Main Title Banner
        self.ln(5)
        self.set_font('Arial', 'B', 16)
        self.set_fill_color(204, 229, 204) # Light green background
        self.set_text_color(0, 0, 0)
        title = 'INSURANCE CLAIM FORM'
        title_w = self.get_string_width(title) + 20
        self.set_x((210 - title_w) / 2)
        self.cell(title_w, 12, title, border=1, ln=1, align='C', fill=True)
        self.ln(8)

    def section_header(self, title):
        # Helper function to create colored section banners
        self.set_font("Arial", 'B', 12)
        self.set_fill_color(240, 240, 240) # Light Grey
        self.set_draw_color(200, 200, 200)
        self.cell(0, 10, f"  {title}", border="TB", ln=1, fill=True)
        self.ln(4)

    def footer(self):
        # 3. Pin the signature block to the absolute bottom of the page
        self.set_y(-45) # 45mm from the bottom
        
        # Declaration Text
        self.set_font("Arial", 'B', 12)
        self.cell(0, 8, "Claimant's Declaration:", ln=1)
        self.set_font("Arial", '', 11)
        self.multi_cell(0, 6, "I hereby declare that the information provided above is accurate and complete to the best of my knowledge.")
        self.ln(8)

        # Physical Signature Lines
        self.set_font("Arial", 'B', 11)
        self.cell(22, 8, "Signature: ")
        
        # Get current position to draw the line
        x = self.get_x()
        y = self.get_y() + 6
        self.set_draw_color(0, 0, 0) # Black lines
        self.set_line_width(0.4)
        self.line(x, y, x + 60, y) # Draw Signature Line
        
        # Date Line
        self.set_x(130)
        self.cell(12, 8, "Date: ")
        x2 = self.get_x()
        self.line(x2, y, x2 + 40, y) # Draw Date Line
        
        # Legal Footer text at the very edge
        self.set_y(-15)
        self.set_font("Arial", 'I', 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, "IAPA Insurance - Internal Processing Document - Ref: ISO-9001", align='C')

def create_inbox():
    if not os.path.exists('data/Inbox'):
        os.makedirs('data/Inbox')

def print_bullet(pdf, label, value=""):
    pdf.set_font("Arial", '', 11)
    pdf.cell(8, 7, chr(149), align='R') # Bullet
    pdf.set_font("Arial", 'B', 11)
    label_width = pdf.get_string_width(label) + 2
    pdf.cell(label_width, 7, label)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 7, value, ln=1)

def generate_pdf_claims(num_claims=10):
    descriptions = [
        "Pipe burst in the kitchen under the sink causing floor damage.",
        "Kitchen fire started from the toaster, smoke damage to cabinets.",
        "Lost my watch somewhere, not really sure where or when it happened.", 
        "Exactly EUR 4900 of cash stolen from my desk drawer while I was out.", 
        "Dropped my phone down the stairs, screen is completely shattered."
    ]

    for i in range(1, num_claims + 1):
        pdf = ClaimPDF()
        pdf.add_page()
        
        policy_id = f"POL-{156057 + i}"
        policy_limit = random.choice([1000, 5000, 10000])
        claim_amount = random.randint(100, policy_limit + 500) 
        desc = random.choice(descriptions)
        today_date = datetime.now().strftime("%Y-%m-%d")

        # --- Section 1: Claimant's Information ---
        pdf.section_header("Claimant's Information")
        print_bullet(pdf, "Full Name: ", "John Doe")
        print_bullet(pdf, "Address: ", "123 Main Street, Dublin")
        print_bullet(pdf, "Contact Number: ", "+353 87 123 4567")
        print_bullet(pdf, "Email Address: ", "johndoe@email.com")
        print_bullet(pdf, "Policy Number: ", policy_id)
        print_bullet(pdf, "Policy Limit: ", f"EUR {policy_limit}")
        pdf.ln(5)

        # --- Section 2: Claim Details ---
        pdf.section_header("Claim Details")
        print_bullet(pdf, "Date of Incident: ", today_date)
        print_bullet(pdf, "Location of Incident: ", "Dublin, Ireland")
        
        pdf.set_font("Arial", '', 11)
        pdf.cell(8, 7, chr(149), align='R')
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(48, 7, "Description of Incident: ")
        pdf.set_font("Arial", '', 11)
        pdf.multi_cell(0, 7, desc)
        pdf.ln(2)
        
        print_bullet(pdf, "Claim Amount (Estimated): ", f"EUR {claim_amount}")
        pdf.ln(5)

        # --- Section 3: Documents Attached ---
        pdf.section_header("Documents Attached")
        print_bullet(pdf, "Incident Report", "")
        print_bullet(pdf, "Medical Reports", "")
        print_bullet(pdf, "Receipts of Expenses", "")
        print_bullet(pdf, "Any Other Supporting Documents", "")
        
        # The Footer automatically handles the signature at the bottom!
        filename = f"data/Inbox/Claim_{policy_id}.pdf"
        pdf.output(filename)
    
    print(f"✅ Generated {num_claims} Enterprise-grade PDF claims in the /Inbox folder.")

if __name__ == "__main__":
    create_inbox()
    generate_pdf_claims()