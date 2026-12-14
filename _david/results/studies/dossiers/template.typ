// Reusable Typst 0.15 Academic Dossier Template — DrugEx NMNAT2 Bachelor's Thesis
// Palette: Slate Navy (#0f172a), Deep Teal (#0f766e), Cobalt (#1d4ed8), Amber (#b45309), Crimson (#b91c1c)

#let c-navy = rgb("#0f172a")
#let c-slate = rgb("#334155")
#let c-muted = rgb("#64748b")
#let c-border = rgb("#cbd5e1")
#let c-bg-soft = rgb("#f8fafc")
#let c-teal = rgb("#0f766e")
#let c-teal-bg = rgb("#f0fdfa")
#let c-blue = rgb("#1d4ed8")
#let c-blue-bg = rgb("#eff6ff")
#let c-amber = rgb("#b45309")
#let c-amber-bg = rgb("#fffbeb")
#let c-red = rgb("#b91c1c")
#let c-red-bg = rgb("#fef2f2")
#let c-purple = rgb("#6d28d9")
#let c-purple-bg = rgb("#f5f3ff")
#let c-green = rgb("#15803d")
#let c-green-bg = rgb("#f0fdf4")

#let fmt(val, digits: 2) = {
  if val == none { return "—" }
  let n = float(val)
  if digits == 0 { return str(calc.round(n)) }
  let scale = calc.pow(10, digits)
  let rounded = calc.round(n * scale) / scale
  let s = str(rounded)
  if not s.contains(".") {
    s = s + "." + "0" * digits
  } else {
    let parts = s.split(".")
    let dec = parts.at(1)
    if dec.len() < digits {
      s = s + "0" * (digits - dec.len())
    }
  }
  s
}

#let fmt-int(val) = {
  if val == none { return "—" }
  let s = str(int(calc.round(float(val))))
  let neg = s.starts-with("-")
  let raw = if neg { s.slice(1) } else { s }
  let n = raw.len()
  let out = ""
  for i in range(n) {
    if i > 0 and calc.rem(n - i, 3) == 0 {
      out += ","
    }
    out += raw.at(i)
  }
  if neg { "−" + out } else { out }
}

#let dossier(
  number: "01",
  title: "Decision Dossier",
  subtitle: "",
  scope: "",
  date: "December 2026",
  body,
) = {
  set document(title: "Dossier " + number + ": " + title, author: "David Kolár — UCT Prague Bachelor's Thesis")
  set page(
    paper: "a4",
    margin: (top: 20mm, bottom: 20mm, left: 17mm, right: 17mm),
    header: context {
      if counter(page).get().first() > 1 {
        set text(size: 7.5pt, fill: c-muted, font: "IBM Plex Sans")
        grid(
          columns: (1fr, auto),
          column-gutter: 10pt,
          [*Dossier #number* — #title],
          [DrugEx 3D-ROCS RL · Target: Human NMNAT2 (EGCG Scaffold Hopping)],
        )
        v(-3pt)
        line(length: 100%, stroke: 0.4pt + c-border)
      }
    },
    footer: context {
      set text(size: 7.5pt, fill: c-muted, font: "IBM Plex Sans")
      line(length: 100%, stroke: 0.4pt + c-border)
      v(-3pt)
      grid(
        columns: (1fr, auto),
        [UCT Prague · Bachelor's Thesis Scientific Decision & Defense Dossier · Live Raw Data],
        [Page #counter(page).display("1 / 1", both: true)],
      )
    },
  )

  set text(font: "IBM Plex Sans", size: 9.2pt, fill: c-navy, lang: "en")
  set par(justify: true, leading: 0.62em, spacing: 0.72em)

  show raw: set text(font: "IBM Plex Mono", size: 8.1pt)
  show heading.where(level: 1): it => {
    v(10pt)
    block(sticky: true, width: 100%, below: 5pt)[
      #text(size: 13.5pt, weight: "bold", fill: c-navy)[#it.body]
      #v(-4pt)
      #line(length: 100%, stroke: 1.1pt + c-teal)
    ]
  }
  show heading.where(level: 2): it => {
    v(7pt)
    block(sticky: true, below: 4pt)[
      #text(size: 10.8pt, weight: "bold", fill: c-blue)[#it.body]
    ]
  }
  show heading.where(level: 3): it => {
    v(4pt)
    block(sticky: true, below: 3pt)[
      #text(size: 9.5pt, weight: "bold", fill: c-slate)[#it.body]
    ]
  }

  // Title banner
  block(
    width: 100%,
    fill: c-navy,
    radius: 4pt,
    inset: (x: 14pt, y: 12pt),
    breakable: false,
  )[
    #text(size: 8pt, weight: "bold", fill: rgb("#5eead4"), tracking: 0.9pt)[
      SCIENTIFIC DECISION & THESIS-DEFENSE DOSSIER #number · HUMAN NMNAT2 (UNIPROT Q9BZQ4)
    ]
    #v(2pt)
    #text(size: 16.5pt, weight: "bold", fill: white)[#title]
    #if subtitle != "" {
      v(1pt)
      text(size: 9.6pt, fill: rgb("#cbd5e1"))[#subtitle]
    }
    #v(5pt)
    #line(length: 100%, stroke: 0.5pt + rgb("#334155"))
    #v(3pt)
    #grid(
      columns: (1fr, auto),
      column-gutter: 12pt,
      text(size: 8pt, fill: rgb("#94a3b8"))[*Scope:* #scope],
      text(size: 8pt, fill: rgb("#94a3b8"))[#date · Live JSON Grounded],
    )
  ]
  v(6pt)
  body
}

#let kpi-strip(items) = {
  block(breakable: false, width: 100%, above: 4pt, below: 8pt)[
    #grid(
      columns: items.map(_ => 1fr),
      gutter: 6pt,
      ..items.map(it => block(
        width: 100%,
        fill: c-bg-soft,
        stroke: 0.6pt + c-border,
        radius: 3pt,
        inset: (x: 7pt, y: 6pt),
      )[
        #text(size: 7pt, weight: "bold", fill: c-muted, tracking: 0.4pt)[#upper(it.label)]
        #v(1pt)
        #text(size: 12pt, weight: "bold", fill: it.at("color", default: c-navy))[#it.value]
        #if "sub" in it {
          v(-1pt)
          text(size: 7.2pt, fill: c-slate)[#it.sub]
        }
      ])
    )
  ]
}

#let transfer-badge(level, note: "") = {
  let (fg, bg) = if level == "HIGH" {
    (c-green, c-green-bg)
  } else if level == "MODERATE" {
    (c-amber, c-amber-bg)
  } else {
    (c-red, c-red-bg)
  }
  box(
    fill: bg,
    stroke: 0.6pt + fg,
    radius: 2.5pt,
    inset: (x: 4.5pt, y: 1.5pt),
    baseline: 15%,
  )[
    #text(size: 7.3pt, weight: "bold", fill: fg)[1-LIGAND 3D-RL TRANSFER: #level]
  ]
  if note != "" {
    h(4pt)
    text(size: 8pt, style: "italic", fill: c-slate)[(#note)]
  }
}

#let decision-header(id, title, verdict, status: "ADOPTED") = {
  let (s-fg, s-bg) = if status == "ADOPTED" {
    (c-teal, c-teal-bg)
  } else if status == "REVISED" {
    (c-blue, c-blue-bg)
  } else if status == "REJECTED" {
    (c-red, c-red-bg)
  } else {
    (c-amber, c-amber-bg)
  }
  v(6pt)
  block(
    width: 100%,
    fill: c-bg-soft,
    stroke: (left: 3pt + s-fg, top: 0.5pt + c-border, right: 0.5pt + c-border, bottom: 0.5pt + c-border),
    radius: (right: 3pt),
    inset: (x: 9pt, y: 6pt),
    breakable: false,
    sticky: true,
  )[
    #grid(
      columns: (1fr, auto),
      column-gutter: 8pt,
      align: horizon,
      [#text(size: 8pt, weight: "bold", fill: s-fg)[DECISION #id] #h(5pt) #text(size: 10.6pt, weight: "bold", fill: c-navy)[#title]],
      box(fill: s-bg, stroke: 0.6pt + s-fg, radius: 2.5pt, inset: (x: 5pt, y: 1.5pt))[
        #text(size: 7.2pt, weight: "bold", fill: s-fg)[#status]
      ],
    )
    #v(2pt)
    #text(size: 8.6pt, fill: c-slate)[*Verdict:* #verdict]
  ]
}

#let callout(label, accent: c-blue, bg: c-blue-bg, breakable: true, body) = {
  block(
    width: 100%,
    fill: bg,
    stroke: (left: 2.2pt + accent, rest: 0.4pt + c-border),
    radius: (right: 2.5pt),
    inset: (x: 8pt, y: 5.5pt),
    above: 4pt,
    below: 5pt,
    breakable: breakable,
  )[
    #block(sticky: true, below: 1.5pt)[
      #text(size: 7.5pt, weight: "bold", fill: accent, tracking: 0.4pt)[#upper(label)]
    ]
    #body
  ]
}

#let block-tech(body) = callout("1. Technology & Mechanism from First Principles", accent: c-blue, bg: c-blue-bg, body)
#let block-predict(body) = callout("2. Predicted Impact & Failure Modes", accent: c-purple, bg: c-purple-bg, breakable: false, body)
#let block-lit(body) = callout("3. Literature Grounding & 1-Ligand 3D-RL Transferability", accent: c-slate, bg: c-bg-soft, body)
#let block-proof(body) = callout("4. Empirical Proof & Live Campaign Evidence", accent: c-teal, bg: c-teal-bg, body)
#let block-counter(body) = callout("5. Counter-Evidence, Limitations & Candid Critique", accent: c-amber, bg: c-amber-bg, breakable: false, body)
#let block-wording(body) = callout("6. Final Decision & Defense-Ready Thesis Wording", accent: c-green, bg: c-green-bg, breakable: false, body)

#let fig-box(path, caption, width: 100%) = {
  block(
    width: 100%,
    breakable: false,
    above: 5pt,
    below: 7pt,
    inset: (x: 4pt, y: 4pt),
    stroke: 0.5pt + c-border,
    radius: 3pt,
    fill: white,
  )[
    #align(center)[#image(path, width: width)]
    #v(2pt)
    #pad(x: 4pt, bottom: 2pt)[
      #text(size: 7.9pt, fill: c-slate)[#caption]
    ]
  ]
}

#let booktabs(headers, rows, aligns: auto, col-widths: auto) = {
  let n = headers.len()
  let al = if aligns == auto {
    range(n).map(i => if i == 0 { left } else { right })
  } else { aligns }
  let cols = if col-widths == auto {
    range(n).map(_ => auto)
  } else { col-widths }
  block(breakable: true, width: 100%, above: 4pt, below: 6pt)[
    #set text(size: 7.8pt)
    #table(
      columns: cols,
      align: al,
      inset: (x: 4.5pt, y: 3.5pt),
      stroke: (x, y) => (
        top: if y == 0 { 1.1pt + c-navy } else if y == 1 { 0.7pt + c-navy } else { 0.25pt + rgb("#e2e8f0") },
        bottom: 0.4pt + c-border,
      ),
      fill: (x, y) => if y == 0 { c-bg-soft } else if calc.odd(y) { white } else { rgb("#f8fafc") },
      table.header(..headers.map(h => strong(h))),
      ..rows.flatten(),
    )
  ]
}
