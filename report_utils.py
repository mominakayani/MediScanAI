
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as ReportLabImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import tempfile
from PIL import Image
from reportlab.lib.units import inch
from reportlab.platypus.flowables import HRFlowable
from datetime import datetime

def generate_pneumonia_report(original_img, heatmap_img, prediction, confidence, clinical_notes="", age=None, gender=None, patient_id=None):
    """
    Generates a professional PDF report for pneumonia detection with visual analysis
    
    Args:
        original_img: PIL Image of original X-ray
        heatmap_img: PIL Image of heatmap overlay
        prediction: Boolean (True for pneumonia)
        confidence: Float (0-1)
        clinical_notes: Optional clinical context
        age: Optional patient age
        gender: Optional patient gender
        patient_id: Optional patient identifier
        
    Returns:
        BytesIO buffer with PDF data
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                          leftMargin=0.75*inch,
                          rightMargin=0.75*inch,
                          topMargin=0.5*inch,
                          bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    
    # Custom Styles
    styles.add(ParagraphStyle(
        name='ReportTitle',
        parent=styles['Title'],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#005b96'),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold'
    ))
    
    styles.add(ParagraphStyle(
        name='SectionHeader',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=colors.HexColor('#005b96'),
        spaceAfter=8,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    ))
    
    styles.add(ParagraphStyle(
        name='DiagnosisPositive',
        parent=styles['Heading2'],
        textColor=colors.HexColor('#d32f2f'),
        backColor=colors.HexColor('#ffebee'),
        fontSize=14,
        borderPadding=(10, 10, 10, 10),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold',
        borderColor=colors.HexColor('#d32f2f'),
        borderWidth=1
    ))
    
    styles.add(ParagraphStyle(
        name='DiagnosisNegative',
        parent=styles['Heading2'],
        textColor=colors.HexColor('#388e3c'),
        backColor=colors.HexColor('#e8f5e9'),
        fontSize=14,
        borderPadding=(10, 10, 10, 10),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold',
        borderColor=colors.HexColor('#388e3c'),
        borderWidth=1
    ))
    
    styles.add(ParagraphStyle(
        name='PatientInfo',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#455a64'),
        spaceAfter=5,
        fontName='Helvetica'
    ))
    
    story = []
    
    # Report Header
    report_date = datetime.now().strftime("%B %d, %Y %H:%M")
    header_data = [
        ["MEDICAL IMAGING REPORT", report_date],
        ["Pneumonia Detection Analysis", ""]
    ]
    
    header_table = Table(header_data, colWidths=[4.5*inch, 1.5*inch])
    header_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (0,-1), 'LEFT'),
        ('ALIGN', (1,0), (1,-1), 'RIGHT'),
        ('VALIGN', (0,0), (-1,-1), 'BOTTOM'),
        ('FONTSIZE', (0,0), (0,0), 14),
        ('FONTSIZE', (0,1), (0,1), 12),
        ('FONTSIZE', (1,0), (1,1), 9),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#005b96')),
        ('FONTNAME', (0,0), (0,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    
    story.append(header_table)
    story.append(HRFlowable(width="100%", thickness=1.5, lineCap='round', color=colors.HexColor('#005b96'), spaceAfter=15))
    
    # Patient Information Section
    patient_info = []
    if patient_id:
        patient_info.append(["Patient ID:", str(patient_id)])
    if age:
        patient_info.append(["Age:", f"{age} years"])
    if gender:
        patient_info.append(["Gender:", gender.capitalize()])
    
    if patient_info:
        patient_info.append(["Report Date:", report_date])
        
        patient_table = Table(patient_info, colWidths=[1.5*inch, 4.5*inch])
        patient_table.setStyle(TableStyle([
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor('#607d8b')),
            ('TEXTCOLOR', (1,0), (1,-1), colors.HexColor('#263238')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ]))
        
        story.append(Paragraph("PATIENT INFORMATION", styles['SectionHeader']))
        story.append(patient_table)
        story.append(Spacer(1, 12))
    
    # Diagnostic Findings Section
    diagnosis_style = 'DiagnosisPositive' if prediction else 'DiagnosisNegative'
    diagnosis_text = "PNEUMONIA DETECTED" if prediction else "NO EVIDENCE OF PNEUMONIA"
    confidence_text = f"Confidence Level: {confidence*100:.1f}%"
    
    findings_content = [
        Paragraph(diagnosis_text, styles[diagnosis_style]),
        Paragraph(confidence_text, styles['PatientInfo']),
    ]
    
    story.append(Paragraph("DIAGNOSTIC FINDINGS", styles['SectionHeader']))
    story.extend(findings_content)
    story.append(Spacer(1, 15))
    
    # Clinical Context
    if clinical_notes:
        story.append(Paragraph("CLINICAL CONTEXT", styles['SectionHeader']))
        notes_box = Table([[clinical_notes]], colWidths=[6*inch])
        notes_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f5f5f5')),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#263238')),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#b0bec5')),
            ('PADDING', (0,0), (-1,-1), 8),
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ]))
        story.append(notes_box)
        story.append(Spacer(1, 20))
    
    # Image Analysis Section
    def add_image_with_caption(img, caption, width=300):
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            img.save(tmp.name, quality=90)
            img_path = tmp.name
        
        img_table = Table([
            [Paragraph(f"<b><font color='#005b96'>{caption}</font></b>", styles['Normal'])],
            [ReportLabImage(img_path, width=width, height=width*0.85)]
        ], colWidths=[6*inch])
        
        img_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ]))
        
        story.append(img_table)
        story.append(Spacer(1, 15))
    
    story.append(Paragraph("IMAGE ANALYSIS", styles['SectionHeader']))
    add_image_with_caption(original_img, "Original Chest Radiograph")
    add_image_with_caption(heatmap_img, "AI-Assisted Heatmap Analysis (Areas of Interest Highlighted)")
    
    # Interpretation Notes
    interpretation = """
    <para>
    <b>Interpretation Notes:</b><br/>
    - This analysis was performed using a deep learning algorithm trained on chest radiographs.<br/>
    - The heatmap highlights regions with features suggestive of pulmonary pathology.<br/>
    - Findings should be correlated with clinical presentation and other diagnostic tests.<br/>
    - False positives and negatives may occur; clinical judgment is essential.
    </para>
    """
    
    story.append(Spacer(1, 15))
    story.append(Paragraph(interpretation, styles['PatientInfo']))
    
    # Footer
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.5, lineCap='round', color=colors.HexColor('#b0bec5'), spaceBefore=10, spaceAfter=10))
    
    disclaimer = """
    <para align=center>
    <font size=8 color='#607d8b'>
    <b>AI-Assisted Diagnostic Report</b> | Generated by MediScanAI v1.0<br/>
    This report is intended to assist qualified healthcare professionals in their clinical decision-making.<br/>

    </font>
    </para>
    """
    
    story.append(Paragraph(disclaimer, styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
=======
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as ReportLabImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import tempfile
from PIL import Image
from reportlab.lib.units import inch
from reportlab.platypus.flowables import HRFlowable
from datetime import datetime

def generate_pneumonia_report(original_img, heatmap_img, prediction, confidence, clinical_notes="", age=None, gender=None, patient_id=None):
    """
    Generates a professional PDF report for pneumonia detection with visual analysis
    
    Args:
        original_img: PIL Image of original X-ray
        heatmap_img: PIL Image of heatmap overlay
        prediction: Boolean (True for pneumonia)
        confidence: Float (0-1)
        clinical_notes: Optional clinical context
        age: Optional patient age
        gender: Optional patient gender
        patient_id: Optional patient identifier
        
    Returns:
        BytesIO buffer with PDF data
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                          leftMargin=0.75*inch,
                          rightMargin=0.75*inch,
                          topMargin=0.5*inch,
                          bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    
    # Custom Styles
    styles.add(ParagraphStyle(
        name='ReportTitle',
        parent=styles['Title'],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#005b96'),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold'
    ))
    
    styles.add(ParagraphStyle(
        name='SectionHeader',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=colors.HexColor('#005b96'),
        spaceAfter=8,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    ))
    
    styles.add(ParagraphStyle(
        name='DiagnosisPositive',
        parent=styles['Heading2'],
        textColor=colors.HexColor('#d32f2f'),
        backColor=colors.HexColor('#ffebee'),
        fontSize=14,
        borderPadding=(10, 10, 10, 10),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold',
        borderColor=colors.HexColor('#d32f2f'),
        borderWidth=1
    ))
    
    styles.add(ParagraphStyle(
        name='DiagnosisNegative',
        parent=styles['Heading2'],
        textColor=colors.HexColor('#388e3c'),
        backColor=colors.HexColor('#e8f5e9'),
        fontSize=14,
        borderPadding=(10, 10, 10, 10),
        spaceAfter=15,
        alignment=1,
        fontName='Helvetica-Bold',
        borderColor=colors.HexColor('#388e3c'),
        borderWidth=1
    ))
    
    styles.add(ParagraphStyle(
        name='PatientInfo',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#455a64'),
        spaceAfter=5,
        fontName='Helvetica'
    ))
    
    story = []
    
    # Report Header
    report_date = datetime.now().strftime("%B %d, %Y %H:%M")
    header_data = [
        ["MEDICAL IMAGING REPORT", report_date],
        ["Pneumonia Detection Analysis", ""]
    ]
    
    header_table = Table(header_data, colWidths=[4.5*inch, 1.5*inch])
    header_table.setStyle(TableStyle([
        ('ALIGN', (0,0), (0,-1), 'LEFT'),
        ('ALIGN', (1,0), (1,-1), 'RIGHT'),
        ('VALIGN', (0,0), (-1,-1), 'BOTTOM'),
        ('FONTSIZE', (0,0), (0,0), 14),
        ('FONTSIZE', (0,1), (0,1), 12),
        ('FONTSIZE', (1,0), (1,1), 9),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#005b96')),
        ('FONTNAME', (0,0), (0,0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    
    story.append(header_table)
    story.append(HRFlowable(width="100%", thickness=1.5, lineCap='round', color=colors.HexColor('#005b96'), spaceAfter=15))
    
    # Patient Information Section
    patient_info = []
    if patient_id:
        patient_info.append(["Patient ID:", str(patient_id)])
    if age:
        patient_info.append(["Age:", f"{age} years"])
    if gender:
        patient_info.append(["Gender:", gender.capitalize()])
    
    if patient_info:
        patient_info.append(["Report Date:", report_date])
        
        patient_table = Table(patient_info, colWidths=[1.5*inch, 4.5*inch])
        patient_table.setStyle(TableStyle([
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('TEXTCOLOR', (0,0), (0,-1), colors.HexColor('#607d8b')),
            ('TEXTCOLOR', (1,0), (1,-1), colors.HexColor('#263238')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ]))
        
        story.append(Paragraph("PATIENT INFORMATION", styles['SectionHeader']))
        story.append(patient_table)
        story.append(Spacer(1, 12))
    
    # Diagnostic Findings Section
    diagnosis_style = 'DiagnosisPositive' if prediction else 'DiagnosisNegative'
    diagnosis_text = "PNEUMONIA DETECTED" if prediction else "NO EVIDENCE OF PNEUMONIA"
    confidence_text = f"Confidence Level: {confidence*100:.1f}%"
    
    findings_content = [
        Paragraph(diagnosis_text, styles[diagnosis_style]),
        Paragraph(confidence_text, styles['PatientInfo']),
    ]
    
    story.append(Paragraph("DIAGNOSTIC FINDINGS", styles['SectionHeader']))
    story.extend(findings_content)
    story.append(Spacer(1, 15))
    
    # Clinical Context
    if clinical_notes:
        story.append(Paragraph("CLINICAL CONTEXT", styles['SectionHeader']))
        notes_box = Table([[clinical_notes]], colWidths=[6*inch])
        notes_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f5f5f5')),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.HexColor('#263238')),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#b0bec5')),
            ('PADDING', (0,0), (-1,-1), 8),
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ]))
        story.append(notes_box)
        story.append(Spacer(1, 20))
    
    # Image Analysis Section
    def add_image_with_caption(img, caption, width=300):
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            img.save(tmp.name, quality=90)
            img_path = tmp.name
        
        img_table = Table([
            [Paragraph(f"<b><font color='#005b96'>{caption}</font></b>", styles['Normal'])],
            [ReportLabImage(img_path, width=width, height=width*0.85)]
        ], colWidths=[6*inch])
        
        img_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ]))
        
        story.append(img_table)
        story.append(Spacer(1, 15))
    
    story.append(Paragraph("IMAGE ANALYSIS", styles['SectionHeader']))
    add_image_with_caption(original_img, "Original Chest Radiograph")
    add_image_with_caption(heatmap_img, "AI-Assisted Heatmap Analysis (Areas of Interest Highlighted)")
    
    # Interpretation Notes
    interpretation = """
    <para>
    <b>Interpretation Notes:</b><br/>
    - This analysis was performed using a deep learning algorithm trained on chest radiographs.<br/>
    - The heatmap highlights regions with features suggestive of pulmonary pathology.<br/>
    - Findings should be correlated with clinical presentation and other diagnostic tests.<br/>
    - False positives and negatives may occur; clinical judgment is essential.
    </para>
    """
    
    story.append(Spacer(1, 15))
    story.append(Paragraph(interpretation, styles['PatientInfo']))
    
    # Footer
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.5, lineCap='round', color=colors.HexColor('#b0bec5'), spaceBefore=10, spaceAfter=10))
    
    disclaimer = """
    <para align=center>
    <font size=8 color='#607d8b'>
    <b>AI-Assisted Diagnostic Report</b> | Generated by MediScanAI v1.0<br/>
    This report is intended to assist qualified healthcare professionals in their clinical decision-making.<br/>

    </font>
    </para>
    """
    
    story.append(Paragraph(disclaimer, styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
