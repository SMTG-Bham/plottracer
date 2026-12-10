# Changelog

## Unreleased

- Plots with a second y-axis on the right, as matplotlib's `twinx` and
  spreadsheets' secondary axes draw them, are read with both y-axes instead
  of being refused. Each curve is written in the units of its own axis, those
  on the right in a column after the y column named after the right axis's
  title, or `y2`. A curve's axis is taken from `--y2`, which picks the curves
  on the right as `-c` or `-m` does, or else from the colours of the axes'
  tick labels, titles or lines, or else from its name in the legend; without
  any of these, plottracer stops and names the curves to give `--y2` for.
  `-p2` and `-l2` calibrate the right axis by hand, with `--log-y2` for a
  logarithmic one. `Axes` has the second axis as `right` and the colour
  that marks each y-axis as `y_colour`, and `--metadata` records them.
  A colour bar's labels, further out than an axis's, are no longer taken for
  a second y-axis.
- Read EPS, PostScript and Illustrator plots from the CLI or with
  `load_postscript`. PDF-compatible AI uses the PDF reader directly.
  PostScript inputs use Ghostscript to preserve vector paths for extraction.
- A missing input is reported as `no such file: 'name'`, whatever its kind.
  A PDF was reported by its path alone.
- Floating-point images with an alpha channel, such as 32-bit TIFFs, are put
  on white like 8- and 16-bit ones, instead of failing.
- Images are turned upright as their EXIF orientation says, as viewers show
  them, so phone photos and tagged scans are no longer read sideways. Images
  with transparency are still read as stored.
- A plot whose y-axis tick labels lie only on the right, as matplotlib's
  `tick_right` draws them, is read with them, at their tick marks right of
  the axis line, with the title and scale factor beside them, and its curves
  are traced in full, from the left end of the x-axis line. It wrote a CSV
  that started in the middle of the plot. A plot whose x-axis tick labels lie
  only on top is refused with a message that names the side, rather than
  blaming the y-axis.
- Axis offsets, such as `+1e3` above the y-axis, are added to the tick
  values instead of being refused, and printed after the ticks. The values of
  such an axis are written with enough significant figures to show their
  variation. A scale factor and offset printed together, as `1e−7+1e4`, and
  offsets written as powers, as `+10³`, were ignored, giving wrong values.
  `Axes` has the offsets as `x_offset` and `y_offset`, and `--metadata`
  records them.
- SVG files styled by `<style>` sheets and classes, as Adobe Illustrator,
  Inkscape's optimised SVG and R's svglite write them, are read with their
  colours. They were read with SVG's defaults, filled in black, so no curve
  was found.
- PDF pages turned by `/Rotate`, as landscape figures on portrait paper are,
  are read as viewers show them. Their axes were read swapped, without a
  warning.
- PDF, SVG and PostScript figures of several plots are split into panels, as
  images are, and each panel is read with its own axes, taking shared axes
  from the panels beside it, into its own CSV. Stacked panels were read with
  one panel's calibration, without a warning, and side-by-side panels were
  refused for a second y-axis.
- In an image, a colour drawn with markers alone, as in a scatter plot,
  gives a point at the middle of each marker without options, and with `-n`
  and `-c`, found as `-m` at the first marker that stands clear of other ink
  finds them. A line was traced through a few of the markers, and the others
  were dropped, without a warning. A colour that looks like markers alone but
  cannot be read so, as when every marker has error bars, warns
  `#1f77b4 looks like markers; give -m X,Y at one of them`.
- Bar charts are read with `--bars`, or `-c RRGGBB:bars`: each bar's middle
  and value, the end away from the bars' baseline, with its edges as
  `y_low`, `y_high`, `x_low` and `x_high` columns. Bars that run across, as
  `barh` draws them, grouped bars, stacked bars and bars below the baseline
  are read too, exactly in PDF and SVG files. Bar charts gave no data: their
  bars were left out as filled areas.
- Area charts and stacked area charts are traced along the upper edges of
  their areas with `--areas`, or `-c RRGGBB:area`, with the lower edges as
  `y_low`, exactly in PDF and SVG files; so are bands picked with `-c`.
  `--stacked` gives each bar's and area's own height, less the layer below.
  The message that a colour was left out as it fills areas names these
  options. `find_area_colours`, `trace_bars` and `trace_areas`, and their PDF
  counterparts, do the same in Python, and `Series` has the `bounds` of bars
  and areas.
- Text in PDF files drawn with ligatures, such as fi and ff, as matplotlib
  3.11 draws them, is read as written. Words were split at each ligature, so
  axis titles read as `Coef f icient`, and legend labels lost their series'
  names.
- The `reproduce` command that `--metadata` records runs for logarithmic axes
  calibrated by hand in a plot with a legend or annotations. It replays the
  recorded axes with `--axes-from`, but kept `--log` and `--log-y2`, which
  need `-p` and `-p2`, so it stopped with a usage error.
- On Linux without a display, `-p` without `-l`, or `-p2` without `-l2`, stops
  with `error: no display to click reference points on; give their positions
  with -l`. Qt aborted the process instead, with a message that suggested
  reinstalling.
- `--axes-from` refuses a record of another page or `--box` of the same file,
  with a message such as `page2.json records page 2, not page 1`. It reused
  the axes of the other page or box, writing wrong values under the wrong
  title without a warning.
- Reference points that disagree, such as a mistyped `-l` location, or points
  on one line that cannot calibrate an axis, are refused with a message that
  names the point furthest off. `Calibration.from_points` refuses a point that
  lies further from the line fitted along an axis than 5% of the points' span
  along it. A typo shifted the curve by 7% of its range, and points on one
  line gave a constant column, without a warning.
- Every column of the CSV header, and every series, has a name of its own. An
  axis title that another title or a fixed column such as `series` or `y_low`
  has too gets its axis after it, as `Value (x)`, and series with the same
  legend label are written as `data 1` and `data 2`, with a message. Headers
  such as `Value,Value` and `series,series,…` were written, and two curves
  with one label could not be told apart.
- An SVG file's `<image>` is read from a file only if it is a regular file in
  the SVG file's folder, or below it, of at most 64 MiB. Others are left out
  with a warning. Images were read from any path, so a crafted SVG could pull
  any image on the disk into the CSV and preview, and one that named
  `/dev/zero` or a pipe exhausted memory or hung. Ghostscript runs with its
  temporary directory set to a private one, as `-dSAFER` gives PostScript
  access to it: with `TMPDIR` unset, a PostScript file could read, write and
  delete files anywhere in `/tmp`.
- Degenerate SVG and PDF inputs end in an `error:` line instead of a
  traceback, and in a batch, the other inputs are still written. SVG arcs
  whose radii overflow or vanish, such as `A 1e200 1e200` or `A 1e-200
  1e-200`, are drawn as SVG draws them, and a page too large to draw at two
  pixels to the point, more than 10⁸ pixels, or of infinite size, is refused
  with a message that suggests `--box`. Arithmetic errors and running out of
  memory end the input that caused them, as other errors do: an
  `OverflowError` lost every other input's CSV.
- Small inputs no longer take gigabytes of memory or minutes. An image thinner
  than 1 to 4, such as a 1 by 500 pixel strip, is padded before OCR, which
  enlarges an image until its shorter side is 736 pixels: the strip took 2.7
  GB, and now takes 0.55 GB. A 200 inch SVG page, which took 3 GB, is refused
  before it is drawn. SVG style sheets' descendant selectors over deeply
  nested groups are matched in polynomial time: 30 levels took 17 s, and 60
  now take a fraction of a second.
- An axis whose dropped tick labels show that it is misread is refused, with a
  message naming them, rather than read wrongly without a warning. Symmetric
  logarithmic (`symlog`) axes, labelled with powers of ten around 0, were read
  as logarithmic from their positive labels, and every value below 1 came out
  as a small positive one. And two or more dropped labels that would be in
  line with the rest if their signs were turned show lost minus signs, as in
  PDF files from matplotlib 3.10 or older, whose axes were read reversed, or
  tick marks read as minus signs, whose curves were written negated. Powers with a minus sign before them,
  such as −10², are read as such.
- Numbers right of a plot that cannot be read as a second y-axis, such as a
  logarithmic right axis whose powers OCR misreads, are named in a warning, as
  every curve is then written in the units of the left axis.
- In images, a second y-axis whose tick marks are drawn in the colour of its
  labels, as matplotlib's `tick_params(colors=…)` draws them, is read. OCR
  read most of the marks as minus signs, so a linear axis was read negated,
  and missed a logarithmic one, whose 10⁰ it read with the mark, starting
  left of the axis line. A dash joined to the axis line is taken for a tick
  mark; a minus sign stands apart and is kept. Labels that start left of the
  line but end right of it are read as the axis if no column is.
- In PDF and SVG files, paths of up to three horizontal and vertical lines,
  such as axis lines drawn as one L, or an axis line with a tick mark at each
  end as d3-axis draws it, are left out as axis lines are. They were traced as
  the longest curve, so a plot's axes were written as its data.
- In PDF and SVG files, a y-axis title over two lines, such as matplotlib
  writes from `"Absorbance\n(arb. units)"`, is read whole. Their boxes run
  tight around the glyphs, so the lines lay further apart than a title's
  should in line heights, and the first was left out; they are now also taken
  as one title within 1.5 font sizes of each other.
- Legend labels without letters, such as the concentrations 0.1, 0.5 and 1.0
  of a legend titled c (mM), are read: in a column of three or more keys as
  long as a row is tall, or among labels with letters. They were skipped, as
  tick labels are numbers too, so the series were numbered instead, and in PDF
  and SVG files the label after one was lost as well, its key lying too far
  from the last read. A key OCR reads as text, such as -0- for a line with a
  circle marker, is not a label, nor is a short glyph, such as the c of a
  legend title, a key.
- In images, bars hanging from the top of the plot, as those of negative
  values or on an inverted y-axis do, are read. They covered most of the
  plot's top, so their colour was taken for the background, and the background
  for a bar as wide as the plot. The colour along the top is now the
  background only if it covers both ends of the top too, as a fill behind the
  plot does.
- EPS and PostScript files that matplotlib writes with its default Type 3
  fonts are read. No tick label could be read from them, as Ghostscript's map
  from their codes to text was for other codes, so 1 read as a control
  character. Each such font is now encoded as Latin-1 before converting, which
  reads digits, minus signs and other Latin-1 characters as matplotlib's
  TrueType fonts (`ps.fonttype = 42`) do; text still unreadable, such as Δ, is
  named in a warning that suggests that setting.
- Tick labels with an SI prefix, a unit or both, as matplotlib's EngFormatter
  writes them, such as 500 Hz, 1 kHz and 1.5 k, are read as numbers, scaled by
  their prefixes. They were not numbers, so an axis labelled so could not be
  read. The units are common SI ones, so words after numbers, such as 3 cats,
  are not; and an axis's labels share one unit, so a label in another, such as
  5 s among kHz, is left out.
- Side-by-side panels with a second y-axis, as matplotlib's twinx draws them,
  or with their y tick labels on the right, are read with their own axes.
  Every tick label between two panels was given to the panel on the right, so
  the left one lost its right axis, and the right one read it as its left
  axis, writing curves in the wrong axis's units without a warning. A panel
  with tick marks on its right now keeps the column of labels just beyond
  them.
- On Linux, the CLI refuses an image that would take more memory to read than
  is available, about 200 bytes per pixel, with a message naming its size,
  rather than being killed when memory runs out. 8-bit images, and opaque ones
  with an alpha channel, as matplotlib saves, are loaded without floating-
  point copies, so such an image is refused in a second rather than after
  filling gigabytes.
- Tick labels at uneven steps over a narrow range, such as the years 2001,
  2004, 2008 and 2015 of a time series, are read as a linear axis. They were
  read as a logarithmic one, as a linear axis's labels count only at even
  steps, while over so narrow a range their logarithms are in line too.
- A second y-axis's tick labels are read with ink that keeps light colours, so
  the raised exponents of a coloured logarithmic right axis from matplotlib
  3.10, which OCR reads as 100, 101 and 102, show its powers, and the axis is
  read rather than named as not read in a warning.
- An x- or y-axis without a title whose tick labels carry a unit, such as 1
  kHz, is named after it, as y (Hz), so the CSV says what unit its values are
  in.
- A row of legend labels with units below the plot, such as 100 K, 200 K and
  300 K, is no longer read as the x-axis's tick labels: such a lowest row gives
  way to the row of plain numbers above it when all the other numbers, such
  as the y-axis's, lie above that row too.
- A right y-axis's tick label beside its short tick mark, near a legend, is no
  longer read as a legend entry. A label without letters now needs a long key
  to be an entry, even when it is aligned with entries labelled in words.
- Side-by-side panels with second y-axes keep their axes' titles: the left
  panel's right-axis title was given to the panel on its right, and in an SVG,
  titles written upwards were also read as legend labels in black, with the
  right axis's tick marks as their keys.
- An untitled y-axis on the right whose tick labels carry a unit is named
  after it too: a second y-axis as y2 (Hz), and a y-axis labelled only on the
  right as y (Hz).
- A legend label without letters, such as a year, beside a marker key is read
  again: a marker stands in for a long key when it is about as tall as it is
  wide and in a column with another entry's key, which keeps tick labels
  beside their tick marks out.
- A legend below the plot, under an x-axis without a title, no longer names
  the x column after its first label. In a PDF or SVG the label is not read as
  the title; in an image, whose legend is read after its axes, a notice says
  the column is named x instead.
- Characters outside Latin-1 in matplotlib's Type 3 PostScript fonts, such as
  the en dash, read by their glyph names, where they read as control
  characters with a warning.
- A legend label without letters aligned with another such label that is a
  legend's, such as the second of two years below an entry in words, is read
  as an entry too, where it was missed.
- PDF files from matplotlib 3.10 or older are read with their minus signs,
  which they draw as shapes rather than text: before negative tick labels, in
  powers such as 10⁻⁵, which read as 10⁵ before, and between the words of a
  title such as time − offset. Negative tick labels were refused.
- Series of markers alone in one shape, such as dots in two colours, keep only
  their own markers. Each took in the other's, as the markers were found by
  shape, which lowered the PlotQA benchmark's dot charts.
- Markers alone centred on an axis, as those at the first category or at 0
  are, are read: the plot area's edge cuts through them, so their shape did
  not fit, and they were missed.
- A data line that passes near a text label, such as the title, is no longer
  painted out as an arrow shaft: a shaft reaches across 75% of the plot's
  longer side at most, labelled or not.
- A colour that draws a few markers spread across the plot, too few pixels to
  span it as a line does, is found, as on a scatter plot of four points beside
  a legend whose keys are painted out.
- `-p` and `-p2` take an ISO 8601 date, such as `2020-01-31`, as a reference
  point's x, and the CSV then gives x as dates (#69). The axis labels are not
  yet read as dates.
- Tracing takes much less memory: a 9.2-megapixel image peaks at 0.75 GB
  rather than 1.84 GB, as colours are matched a block of rows at a time (#65).
  The CLI now refuses an image only if it would take more than about 100 bytes
  per pixel of the memory available, rather than 200.
- A few markers a colour are found when one of them is overlapped by another
  colour's, or when they reach across a quarter of the plot, as on PlotQA's
  charts whose first markers sit on the y-axis (#110).
- A line drawn many pixels thick, as one is at 1200 dpi, is traced rather than
  left out as filling areas: it reaches across the plot, thin beside its
  height, and does not end at one row as bars and areas do (#111).
- Dates in the CSV keep their hours when the points span only days: they are
  written with as many more figures as the largest date has before its span's,
  as an axis with an offset is. A `--metadata` command that replays the axes
  with `--axes-from` gives x as dates again (#69).
- A thin layer of a stacked area chart stays an area with `--areas`, rather
  than being taken for a line drawn thick, as only a thick line has the
  background around most of it (#111).
- `--symlog AXIS=C` calibrates a symmetric logarithmic (symlog) axis from `-p`
  reference points, linear within C of 0 and logarithmic beyond, as matplotlib
  draws it (#104). Such an axis is not yet read from its tick labels.
- With `-m`, a legend key's marker is scaled to the size of its colour's
  markers in the plot when the legend draws them smaller or larger, as
  PlotQA's does, and markers the y- or x-axis cuts through are found too
  (#53). On the 102 PlotQA charts, markers mode's mean numeric F1 rises from
  0.047 to 0.587.
- An x-axis in a drawing labelled with dates, such as `2020-03`, `2020-03-15`
  or `Mar 2020`, is read as dates, at months' uneven steps, with labels that
  the drawing runs together parted; the ticks are printed and the CSV written
  as dates, and a replay with `--axes-from` writes them too (#69). Dates in
  the tick labels of an image are not yet read.
- Tick labels in small print, whose digits break into pieces of ink, such as
  PlotQA's years written upwards, are no longer refused as having lost
  characters: pieces that overlap along the line of text count as one
  character, while a decimal point, beside the digits, still counts (#52).
  Automatic mode's mean numeric F1 on the 102 PlotQA charts rises from 0.245
  to 0.499.
- A line drawn with markers on it, as `"o-"` draws one, is one series, the
  line, so that `-n` counts it once; markers scattered about a line of their
  colour, such as data about a fit, are still a series of their own (#52). On
  the benchmark's ChartX charts, 11 such charts had a line counted twice and
  another series left out. The markers can still be chosen with
  `-c COLOUR:markers`, and the option printed for the line names its style.
- When `-n` asks for more curves than are left once reference lines are taken
  out, they are looked for again with them, as a nearly level series looks
  like one, and a notice says so (#55).
- Tick labels that span years, such as financial years written 2008-09, are
  not read as dates, though they are written as ISO months are (#69).
- With `-m`, a legend key is scaled to its colour's markers in the plot from
  ink that lies nearer its colour than grey does, so that the letters of grey
  text, round and alike, are no longer taken for the markers of an olive or
  dark red key, and matched in its place (#53). On the benchmark's PlotQA
  charts, markers mode rises from 0.587 to 0.743, and its p95 error from 0.15
  to 0.0028 of the range.
- An x-axis labelled with words, such as months or countries, is read as
  categories, in an image or a drawing, if no row of numbers is found for it,
  and the CSV gives each curve at each category, by name (#54). The benchmark
  scores such charts by name.
- Tick labels read twice at one place, as OCR may read one, no longer stop the
  reading with a division by zero (#52).
- With `-m`, a key's markers are matched in ink of its own hue, so grey text
  is no longer matched for a key near grey, such as a brown, and a key is
  scaled to its colour's markers in the plot even if there are only one or two
  of them (#112). On the benchmark's PlotQA charts, markers mode rises from
  0.743 to 0.758.
- Legend keys of near hues but different lightness, such as olive and dark
  goldenrod, or black and a dark olive, are told apart with -m instead of
  being taken for one colour, whose markers were then found for neither. A key
  is sized from the round pieces of its colour in the plot alone, so a marker
  that an axis cuts in half no longer keeps it from being sized by a whole
  one.
- A colour image with little ink on a large white page, such as a few markers,
  is no longer reported as greyscale: the share of coloured pixels is taken
  among its ink, not among all its pixels. Every PlotQA chart was reported as
  greyscale.
- An image whose boxes of lines are taken for the axes of several panels, none
  of which can be read, such as a plot with a framed legend beside it, as
  PlotQA draws one, is read as one plot if it can be, instead of being
  refused.
- A symmetric logarithmic (symlog) axis, as matplotlib's symlog scale draws
  one, with labels such as -10, -1, 0, 1, 10, is read from its tick labels in
  images, PDFs and SVGs, instead of being refused: its linear threshold is the
  one, 1, 2 or 5 times a power of ten, that puts the most labels in line, and
  the axis notice names it, as in symlog y-axis, linear within 1 of 0.
  --metadata records it, as for --symlog. Labels that look so but are in line
  on no such scale, as with another linscale, are still refused.
- A row of years at even steps across the plot but uneven steps in years, such
  as 2003, 2004, 2006 and 2012, as PlotQA draws them, is read as categories,
  instead of being refused or read from the three that are in line. A dash
  that OCR reads before a year written up or down, from its tick mark, is left
  out.
- Thin grey tick labels, which Otsu's method splits into pieces, are no longer
  taken for labels that OCR lost characters of: their pieces are counted in
  ink that keeps light colours.
- Legend keys of one colour, drawn with different markers in a JPEG, whose
  noise spreads their colours several degrees apart, are still taken for one
  colour: keys merge within the larger of 5 degrees and the spread of their
  own pixels' colours, at most 10 degrees. A key whose colour has only two
  pieces in the plot, unlike in size, is no longer scaled to nothing, which
  failed with an OpenCV error.
- Dates are read from an image's x-axis labels too, such as 2020-03 or Mar
  2020: a row of labels that OCR runs together, or misreads whole, is parted
  at the gaps between them and each read again, and dates run together are
  placed on their own ink, not by their characters' share of the line. A
  legend key is no longer taken from a character of a word beside it on the
  same line (#69).
- In markers mode, a legend key of the colour of a title within the plot's
  area, such as black, is sized by the plot's markers again, not by the
  title's round letters and the dots of its i's, which left it too small to
  find any marker. Markers in a row, as of a dense level series, even
  touching in pairs, are not taken for a word's letters (#112).
- When no tick labels are found, each label beside the axes is enlarged and
  read alone in images of any size, not only in small ones, as OCR misses lone
  digits, such as PlotQA's y labels of 0, 2, 4; the labels are found beyond
  tick marks outside the axes, and a label's digits are kept together (#52).
- A colour drawn in one solid line across the plot, rather than in two or
  more or a dashed one, is no longer left out as a grid's, so a series that
  runs perfectly level is found when -n asks for it, as it is when nearly
  level. One at the edge of the plot area is still a grid's, as the grid
  line at the lowest tick is (#55).
- The benchmark is measured again at 5ffead9: PlotQA dot-line charts score
  0.682 automatically, from 0.499, and 0.813 with marker hints, from 0.758,
  and all 202 charts 0.652, from 0.557.
- The benchmark is measured again at cd84a58: ChartX line charts score 0.777
  automatically, from 0.731, ChartX numeric line charts 0.532, from 0.513, and
  all 202 charts 0.669, from 0.652, as a series that runs level is no longer
  left out as a grid. Measured again at 1bca060, PlotQA dot-line charts score
  0.822 with marker hints, from 0.813.
- In markers mode, a marker centred just outside the plot area's left or
  bottom edge, as at a first category given as a reference point with -l, is
  found from the little of it inside, at least as high as a disc's chord
  there, rather than only from a piece as high as a whole marker (#112).

## 0.2.0 (2026-11-26)

- Renamed from figrecover to plottracer: the distribution, the command, the
  Python package (`import plottracer`, `python -m plottracer`) and the
  version key in `--metadata` JSON files, which was `"figrecover"`. The
  repository moved to `SMTG-Bham/plottracer`.
- Released on PyPI, so `pip install plottracer` and
  `uv tool install plottracer` install it. Publishing a GitHub release
  publishes it to PyPI with trusted publishing.

## 0.1.0 (2026-11-24)

The first release.

- GitHub provides a software citation from `CITATION.cff`. CI validates its
  format and checks the version against the package metadata.
- The CLI accepts multiple input files and adds a `source` column to the CSV.
  `--metadata` records input hashes, calibration and series selections.
  `--axes-from` reuses recorded ticks and titles for a matching single plot.
- `--figure` selects a captioned figure on a PDF page. Shared legends can
  name series across panels. Recognised legend rows are masked inside the
  axes, including rows in unframed legends.
- `--classes` shows detected plot objects. A matching legend label can
  identify a mean, replicate or fitted curve. `--mask` excludes a rectangle,
  and the CLI reports calibrated positions for detected reference lines.
- `--trace-range` adds the outer pixel edges of each measured raster stroke
  to the CSV in data units. Tick recognition handles smaller labels, and
  tracing handles thick crossings, translucent bands and regular halftone
  screens.
- The public benchmark records 406 digitization attempts on 202 ChartX and
  PlotQA charts. It includes per-chart scores and reproduction commands.
  [Benchmark results](benchmarks/README.md)
- The `plottracer` command writes the curves in an image of a plot as CSV, in
  the plot's own units, from three or more reference points.
- Curves are told apart by colour, even neighbouring colours of a colour map,
  and found by the direction of their ink from the background, so lines
  thinner than a pixel and translucent lines are found too, and picked by
  their nominal colours with `-c`. The CLI prints measured stroke colours,
  such as `2ca02c` for matplotlib's green, and ranks them by pixel count.
  Where translucent bands overlap is not taken for a curve. When `-n` finds
  too few curves, it names those found and the colours left out, and why;
  a colour taken as one curve warns when it crosses most columns more than
  once; and it says when an image is greyscale. The edges of
  a dark curve are no longer taken for a lighter grey curve, and grid lines
  broken by the curves over them, or dashed, are skipped.
  `examples/benchmark_colours.py` measures finding several series by
  colour.
  `-n` traces the most common curve colours and prints the matching `-c`
  options to reuse for similar plots, skipping filled areas and grid lines of
  any shade, and `-c` traces the curves nearest to given colours. With several
  curves, the CSV has a `series` column.
- A curve that crosses a column more than once, such as a loop, gives a point
  on each side, and short marks beside a curve, such as the caps of error
  bars, are ignored, as is ink of other colours, such as the black arrow of
  an annotation among coloured curves. A frame around the axes, as
  matplotlib draws, is left out. Insets and legends inside a frame of their
  own are painted out with all they hold, so an inset's curve or a legend's
  key in a curve's colour is not traced as part of that curve, and an
  inset's markers are not taken for a series' with `-m`; step plots, bars,
  shaded spans, grid lines and boxes drawn around part of a curve are kept.
- Curves that share a colour are told apart by how they are drawn. In
  images, each curve of a colour is followed through the places where it
  crosses or touches another, and across the gaps between its dashes, and
  named by its dashes `solid`, `dashed`, `dotted` or `dashdot`; a dashed or
  dotted curve gives a point in every column. In PDF files, lines are told
  apart by their widths and dashes, separate lines of one style stay apart,
  and markers by their shapes and fills. `-n` lists each as a curve and
  prints options such as `-c 000000:dashed`, while a plain `-c` takes every
  curve of its colour, and the preview draws curves that share a colour in
  colours of their own. Markers and a line in one colour, such as data and a
  fit, give the markers as a series of points and the line as a curve.
  `find_series`, `trace_series`, `find_pdf_series` and `trace_pdf_series`
  return them as `Series`, each with its colour, style, width and points.
- `-m` tells series apart by the shapes of their markers, such as squares,
  diamonds, open circles and crosses, cut out of the legend, for plots whose
  series share a colour, as many spreadsheet charts do. It gives a point at
  the middle of each marker, allowing for lines and error bars across them.
- `-m` tells series apart by the colours of their markers too, so series of
  one shape in several colours, or that mix shapes and colours, are found
  apart. Markers that look alike at the image's size, such as circles,
  hexagons and octagons 8 pixels across, are fitted to a fraction of a pixel
  and told apart, with a warning of the keys alike; markers partly hidden
  under others are found by what shows of them; and plottracer prints how
  many markers of each series are ambiguous or probably hidden, and where,
  and warns of a series without markers. Legends in small type, whose lines
  are short, and JPEG images, down to quality 25, work too.
  `find_marker_series` gives these details.
- Reference points can be clicked on, after which plottracer prints the
  matching `-l` options to reuse for similar plots.
- With the `ocr` extra, plottracer reads the axes when `-p` is left out: it
  calibrates each image from its tick labels, including thousands separators,
  decimal commas, percentages and exponents, applying scale factors such as
  `1e-5` printed beside an axis or `×10⁻³` written in its title, traces from
  where the axis lines cross, and names the CSV columns after the axis titles.
  Titles can run over several lines, as `\n` breaks them, and be aligned with
  either end of their axes; y-axis titles written upwards are read turned
  upright, so OCR no longer splits or misreads them; and the second lines of
  tick labels broken over lines, such as units, are not taken for the x-axis
  title. It reads tick labels written upwards, reads y-axis tick labels
  written upwards or downwards, which OCR runs together and misreads, again
  turned a quarter turn whichever way it reads them more surely, reads those
  written at a slant again turned level if OCR misread them, places the ticks
  of rotated labels at their tick marks, whether the labels end at them or
  lie beside them, reads plots without axis lines, and refuses a second
  y-axis on the right. Tick labels in which OCR mistook letters for digits,
  such as `1O` or `l.5`, or dashes for minus signs, are read as they were
  written, and those misread as other digits, off the even steps of a linear
  axis, such as 758 among 250 and 500, are dropped. Titles keep their Greek
  letters, symbols, superscripts and subscripts, such as Δ, μm, CO₂ and mg
  L⁻¹, each written one way however OCR reads it. OCR runs one thread for
  each processor the process may use, not each of the machine's, so a batch
  job given a few processors of a large node no longer starts a thread for
  every processor of the node and prints an error for each it cannot pin.
- With the `ocr` extra, a figure of several plots, such as panels labelled
  (a), (b), (c), is read panel by panel: each is found by its axis lines,
  read from its own part of the image, and named after its label, taking the
  letters in reading order where OCR misreads or misses some, such as (b) as
  (p). `-o` writes a CSV for each panel, such as `out_a.csv`, and standard
  output gets one with a panel column. Each label is painted over before
  tracing, and is not read as another panel's title. Panels that share an
  axis, labelled only on the outer panels, as matplotlib's `sharex` and
  `sharey` draw them, take the axis and its title from the panel beside them
  that lines up with them. Panels that cannot be read, such as colour bars,
  are left out with a warning. An inset inside a frame in a panel's axes is
  read as a panel of its own, with its own axes, from the text around it,
  while the panel is traced with it painted out: `-o out.csv` writes a plot
  with an inset to `out.csv` and `out_inset.csv`, and an inset of panel (b)
  to `out_b_inset.csv`. Frames whose axes cannot be read, such as legends,
  stay painted out, without a warning. `read_panels` gives each inset after
  its panel, as its `inset_of`. Scale factors are read only where plotting
  libraries print them, so that of a panel below is not taken for one of the
  x-axis above.
- With the `ocr` extra, tick labels rotated to any angle are read, on either
  axis: plottracer finds their slant from the ink of their characters and,
  if OCR misread them, reads them again turned level, or a quarter turn each
  way if they are written up or down, such as single digits written
  downwards or negative labels run together as `-0.25-0.50`. Rotated labels
  centred on their tick marks lie at the marks. A label that OCR read as
  fewer characters than are drawn, such as `5` for `0.5`, is dropped, and an
  axis left with too few is refused rather than read ten times too large.
- Logarithmic axes work too. plottracer finds them itself when it reads the
  axes, including tick labels written as powers, such as 10⁻² or 2⁵, even
  where OCR misses the superscripts; and `--log` names them for `-p`.
- Reversed axes, whose values fall from left to right or from bottom to top,
  work too, when plottracer reads the axes or with `-p` reference points on
  the axis lines.
- With the `pdf` extra, plottracer reads plots in PDF files exactly, from what
  they draw rather than from pixels: the axes from the PDF's text, with its
  superscripts and subscripts, and their ticks at their tick marks; and the
  curves as the points their paths pass through, told apart by colour, without
  axis lines, tick marks, grid lines, legend keys, frames, filled areas or
  points hidden beyond the axes. Markers, as in scatter plots, give the points
  they mark, exactly, told apart by colour, or by their shapes with `-m`,
  given positions in points; markers in legends and the caps of error bars are
  left out. Curves drawn as images in the PDF are traced as in an image and
  placed on the page. `--page` and `--box` choose the page and the part of it
  to read, such as one figure on a page of a paper, and positions on the page
  are in points.
- plottracer reads plots in SVG files exactly too, without an extra, as it
  reads them in PDF files: their paths through their transforms, viewBoxes and
  clip paths, with their colours, stroke widths and dash patterns; markers
  drawn with `<use>`; text from `<text>` and `<tspan>` elements, rotated, with
  superscripts and subscripts raised by `baseline-shift` or `dy`, or from the
  comments before matplotlib's glyph outlines and mathtext, written plainly;
  and images, as data URIs or files. `.svgz` files are read too, and files
  that declare XML entities, such as the billion laughs, are refused. The
  preview is drawn with OpenCV. `load_svg` and `render_svg` do the same in
  Python, and `examples/make_examples.py` saves five examples as SVG files,
  with and without text drawn as glyph outlines.
- `--error-bars` reads the error bars of markers, and adds their bounds to
  the CSV as `y_low` and `y_high` columns, and `x_low` and `x_high` if any
  run across, in the plot's units, with a row for each marker; the preview
  draws them. In images, the bars are followed from each colour's filled
  markers, or with `-m` from the markers found, to their ends or caps, and
  ends hidden by other colours are left empty. In PDF files, they are read
  exactly, from the straight lines through the points, matched by where
  they lie, including one-sided bars and bars in another colour than their
  markers. Error bars and their caps are left out of the curves traced in
  images, with or without the option, so bars longer on one side, or
  across, no longer pull a curve away from its points, and the arrowheads
  of one-sided bars in PDF files are not taken for markers. The library
  has `find_error_bars`, `find_marker_error_bars` and `find_pdf_error_bars`,
  which return an `ErrorBars` for each series.
- `--preview` saves a faded copy of the image with each recovered curve drawn
  in its colour, and `--remove-grid` paints over grid lines before tracing.
- Transparent pixels are treated as white, and plots with a dark background
  work as well as light ones. Pixel positions are those of pixel centres.
- Images whose axes are turned by up to 10°, as scans often are, are levelled
  before they are read, and plottracer says so: it finds the angle from their
  long straight lines, horizontal and vertical, to within 0.01°, and turns
  the image back. A turn of a quarter of a degree had the axis lines or the
  frame traced as part of a curve. `-l` and `-m` positions are those in the
  image as given, and the preview is drawn on it. `--level` sets the angle by
  hand and `--no-level` reads the image as it is; `level_image`, which
  returns a `Levelling` to turn positions with, and `find_skew` do the same
  in Python.
- Reference points must be finite numbers, and `-l` positions must lie on the
  image. Points taken up to 12 pixels below or left of the axis lines trace
  the same points as those taken on them, rather than crashing or finding
  no curve. `-o` and `--preview` refuse to overwrite the image, or each other.
- A typed Python API: `Calibration`, with linear or logarithmic axes,
  `load_image`, `remove_grid`, `find_colours`, `trace_curves`, `trace_curve`,
  `find_markers` and, with the `ocr` extra, `read_axes`, and `read_panels`,
  which returns a `Panel` for each plot in a figure; and, with the `pdf`
  extra, `load_pdf`, `read_pdf_axes`, `find_pdf_colours`, `trace_pdf_curves`,
  `find_pdf_markers`, `render_pdf` and `remove_pdf_grid`.
- Requires Python 3.14 on Linux, with NumPy and OpenCV.
