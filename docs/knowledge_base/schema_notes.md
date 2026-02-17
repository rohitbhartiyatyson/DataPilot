# Chinook Schema Notes

## Identifiers
- Table and column names in Chinook use double-quoted identifiers in SQLite (e.g. `"Artist"`, `"AlbumId"`). Use the same quoting in generated SQL for consistency.

## Employee Hierarchy
- The **Employee** table contains a **ReportsTo** column which is a self-join to **EmployeeId**, representing the management hierarchy. **ReportsTo** is NULL for the top-level employee (e.g. the general manager).

## Invoice and InvoiceLine
- **Invoice** stores one row per invoice with **Total** (invoice total), **InvoiceDate**, **CustomerId**, and billing address fields.
- **InvoiceLine** stores line items: **InvoiceId**, **TrackId**, **UnitPrice**, **Quantity**. Revenue for a line is UnitPrice * Quantity.

## Key Primary Keys
- **Artist**: ArtistId  
- **Album**: AlbumId (ArtistId FK)  
- **Track**: TrackId (AlbumId, MediaTypeId, GenreId FKs)  
- **Customer**: CustomerId (SupportRepId FK to Employee)  
- **Invoice**: InvoiceId (CustomerId FK)  
- **InvoiceLine**: InvoiceLineId (InvoiceId, TrackId FKs)  
- **Genre**: GenreId  
- **MediaType**: MediaTypeId  
- **Playlist**: PlaylistId  
- **PlaylistTrack**: composite (PlaylistId, TrackId)  
- **Employee**: EmployeeId (ReportsTo FK to self)
