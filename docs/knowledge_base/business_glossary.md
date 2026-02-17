# Chinook Business Glossary

## Revenue and Invoicing
- **Revenue** is defined as the sum of `UnitPrice * Quantity` in the **InvoiceLine** table (invoice line items). For high-level totals by invoice, use the **Invoice** table's **Total** column, which already stores the invoice total.
- **Top markets** are defined by total revenue (sum of invoice totals or sum of UnitPrice * Quantity), not by total number of customers. To rank countries by revenue, aggregate from **Invoice** joined to **Customer** on **CustomerId**, then GROUP BY **Country** and SUM(**Total**).

## Table Relationships
- The **Artist** table connects to **Track** through **Album**: Artist has **ArtistId**; Album has **ArtistId** (FK to Artist) and **AlbumId**; Track has **AlbumId** (FK to Album). So to get tracks by artist: Artist -> Album -> Track.
- **Genre** links to **Track** via **GenreId**. **MediaType** links to **Track** via **MediaTypeId**.
- **Customer** has **SupportRepId** referencing **Employee** (**EmployeeId**), representing the support representative for that customer.
- **Invoice** links to **Customer** via **CustomerId**. **InvoiceLine** links to **Invoice** via **InvoiceId** and to **Track** via **TrackId**.

## Playlists
- **PlaylistTrack** is a junction table linking **Playlist** (PlaylistId) to **Track** (TrackId). A playlist contains many tracks; a track can be in many playlists.
